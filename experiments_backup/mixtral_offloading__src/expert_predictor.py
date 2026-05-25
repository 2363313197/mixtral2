from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from torch import nn


class ExpertPredictorMLP(nn.Module):
    """Layer-aware routing predictor for prefill/decode.

    Optional decode-history features can be concatenated when enabled.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_experts: int = 8,
        mlp_hidden_dim: int = 512,
        num_layers: int = 32,
        use_layer_embedding: bool = True,
        layer_embedding_dim: int = 64,
        use_current_router_probs: bool = True,
        use_layer_specific_heads: bool = True,
        use_decode_history: bool = False,
        use_prev_router_probs: bool = False,
        use_prev_top2_multihot: bool = False,
        use_recent_usage_w4: bool = False,
        use_recent_usage_w8: bool = False,
        use_prev_router_window_w4: bool = False,
        use_prev_top2_window_w4: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.mlp_hidden_dim = mlp_hidden_dim
        self.num_layers = num_layers
        self.use_layer_embedding = use_layer_embedding
        self.layer_embedding_dim = layer_embedding_dim
        self.use_current_router_probs = use_current_router_probs
        self.use_layer_specific_heads = use_layer_specific_heads

        self.use_decode_history = use_decode_history
        self.use_prev_router_probs = use_prev_router_probs
        self.use_prev_top2_multihot = use_prev_top2_multihot
        self.use_recent_usage_w4 = use_recent_usage_w4
        self.use_recent_usage_w8 = use_recent_usage_w8
        self.use_prev_router_window_w4 = use_prev_router_window_w4
        self.use_prev_top2_window_w4 = use_prev_top2_window_w4

        self.layer_embedding = None
        input_dim = hidden_dim

        if self.use_layer_embedding:
            self.layer_embedding = nn.Embedding(num_layers, layer_embedding_dim)
            input_dim += layer_embedding_dim

        if self.use_current_router_probs:
            input_dim += num_experts

        if self.use_decode_history:
            if self.use_prev_router_probs:
                input_dim += num_experts
            if self.use_prev_top2_multihot:
                input_dim += num_experts
            if self.use_recent_usage_w4:
                input_dim += num_experts
            if self.use_recent_usage_w8:
                input_dim += num_experts
            if self.use_prev_router_window_w4:
                input_dim += 4 * num_experts
            if self.use_prev_top2_window_w4:
                input_dim += 4 * num_experts

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.GELU(),
        )

        if self.use_layer_specific_heads:
            self.head_next1_by_layer = nn.ModuleList(
                [nn.Linear(mlp_hidden_dim, num_experts) for _ in range(num_layers)]
            )
            self.head_next2_by_layer = nn.ModuleList(
                [nn.Linear(mlp_hidden_dim, num_experts) for _ in range(num_layers)]
            )
            self.head_next1 = None
            self.head_next2 = None
        else:
            self.head_next1 = nn.Linear(mlp_hidden_dim, num_experts)
            self.head_next2 = nn.Linear(mlp_hidden_dim, num_experts)
            self.head_next1_by_layer = None
            self.head_next2_by_layer = None

    def _flatten_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.dim() == 3:
            return hidden_states.reshape(-1, hidden_states.size(-1))
        if hidden_states.dim() == 2:
            return hidden_states
        raise ValueError(f"Unsupported hidden_states rank: {hidden_states.dim()}")

    def _ensure_source_layers(self, source_layers: Optional[torch.Tensor], n: int, device: torch.device) -> torch.Tensor:
        if source_layers is None:
            return torch.zeros((n,), dtype=torch.long, device=device)
        if source_layers.dim() != 1:
            source_layers = source_layers.reshape(-1)
        if source_layers.size(0) != n:
            raise ValueError(f"source_layers size mismatch: expected {n}, got {source_layers.size(0)}")
        return source_layers.to(device=device, dtype=torch.long)

    def _ensure_feature_2d(
        self,
        x: Optional[torch.Tensor],
        n: int,
        device: torch.device,
        dtype: torch.dtype,
        name: str,
    ) -> torch.Tensor:
        if x is None:
            return torch.zeros((n, self.num_experts), dtype=dtype, device=device)
        if x.dim() != 2 or x.size(1) != self.num_experts:
            raise ValueError(f"{name} must be [N, {self.num_experts}], got {tuple(x.shape)}")
        if x.size(0) != n:
            raise ValueError(f"{name} size mismatch: expected {n}, got {x.size(0)}")
        return x.to(device=device, dtype=dtype)

    def _ensure_router_probs(self, current_router_probs: Optional[torch.Tensor], n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self._ensure_feature_2d(current_router_probs, n, device, dtype, "current_router_probs")

    def _ensure_feature_w4(self, x: Optional[torch.Tensor], n: int, device: torch.device, dtype: torch.dtype, name: str) -> torch.Tensor:
        if x is None:
            return torch.zeros((n, self.num_experts * 4), dtype=dtype, device=device)
        if x.dim() == 3:
            if x.size(1) != 4 or x.size(2) != self.num_experts:
                raise ValueError(f"{name} must be [N, 4, {self.num_experts}], got {tuple(x.shape)}")
            if x.size(0) != n:
                raise ValueError(f"{name} size mismatch: expected {n}, got {x.size(0)}")
            x = x.reshape(n, -1)
        elif x.dim() == 2:
            if x.size(1) != self.num_experts * 4:
                raise ValueError(f"{name} must be [N, {self.num_experts * 4}], got {tuple(x.shape)}")
            if x.size(0) != n:
                raise ValueError(f"{name} size mismatch: expected {n}, got {x.size(0)}")
        else:
            raise ValueError(f"{name} must be rank-2 or rank-3, got rank={x.dim()}")
        return x.to(device=device, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        source_layers: Optional[torch.Tensor] = None,
        current_router_probs: Optional[torch.Tensor] = None,
        prev_same_layer_router_probs: Optional[torch.Tensor] = None,
        prev_same_layer_top2_multihot: Optional[torch.Tensor] = None,
        recent_same_layer_expert_usage_w4: Optional[torch.Tensor] = None,
        recent_same_layer_expert_usage_w8: Optional[torch.Tensor] = None,
        prev_same_layer_router_probs_w4: Optional[torch.Tensor] = None,
        prev_same_layer_top2_multihot_w4: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        flat_states = self._flatten_hidden(hidden_states)

        input_dtype = self.backbone[0].weight.dtype
        if flat_states.dtype != input_dtype:
            flat_states = flat_states.to(input_dtype)

        n = flat_states.size(0)
        device = flat_states.device

        source_layers_t = self._ensure_source_layers(source_layers, n, device)

        features = [flat_states]
        if self.use_layer_embedding:
            emb = self.layer_embedding(source_layers_t)
            if emb.dtype != input_dtype:
                emb = emb.to(input_dtype)
            features.append(emb)

        if self.use_current_router_probs:
            features.append(self._ensure_router_probs(current_router_probs, n, device, input_dtype))

        if self.use_decode_history:
            if self.use_prev_router_probs:
                features.append(self._ensure_feature_2d(prev_same_layer_router_probs, n, device, input_dtype, "prev_same_layer_router_probs"))
            if self.use_prev_top2_multihot:
                features.append(self._ensure_feature_2d(prev_same_layer_top2_multihot, n, device, input_dtype, "prev_same_layer_top2_multihot"))
            if self.use_recent_usage_w4:
                features.append(self._ensure_feature_2d(recent_same_layer_expert_usage_w4, n, device, input_dtype, "recent_same_layer_expert_usage_w4"))
            if self.use_recent_usage_w8:
                features.append(self._ensure_feature_2d(recent_same_layer_expert_usage_w8, n, device, input_dtype, "recent_same_layer_expert_usage_w8"))
            if self.use_prev_router_window_w4:
                features.append(self._ensure_feature_w4(prev_same_layer_router_probs_w4, n, device, input_dtype, "prev_same_layer_router_probs_w4"))
            if self.use_prev_top2_window_w4:
                features.append(self._ensure_feature_w4(prev_same_layer_top2_multihot_w4, n, device, input_dtype, "prev_same_layer_top2_multihot_w4"))

        x = torch.cat(features, dim=-1)
        h = self.backbone(x)

        if self.use_layer_specific_heads:
            logits_next1 = torch.zeros((n, self.num_experts), dtype=h.dtype, device=device)
            logits_next2 = torch.zeros((n, self.num_experts), dtype=h.dtype, device=device)

            for layer_idx in source_layers_t.unique().tolist():
                if layer_idx < 0 or layer_idx >= self.num_layers:
                    continue
                mask = source_layers_t == layer_idx
                if not mask.any():
                    continue
                logits_next1[mask] = self.head_next1_by_layer[layer_idx](h[mask])
                logits_next2[mask] = self.head_next2_by_layer[layer_idx](h[mask])
        else:
            logits_next1 = self.head_next1(h)
            logits_next2 = self.head_next2(h)

        return {
            "logits_next1": logits_next1,
            "logits_next2": logits_next2,
        }

    @torch.inference_mode()
    def predict_top2(
        self,
        hidden_states: torch.Tensor,
        source_layers: Optional[torch.Tensor] = None,
        current_router_probs: Optional[torch.Tensor] = None,
        prev_same_layer_router_probs: Optional[torch.Tensor] = None,
        prev_same_layer_top2_multihot: Optional[torch.Tensor] = None,
        recent_same_layer_expert_usage_w4: Optional[torch.Tensor] = None,
        recent_same_layer_expert_usage_w8: Optional[torch.Tensor] = None,
        prev_same_layer_router_probs_w4: Optional[torch.Tensor] = None,
        prev_same_layer_top2_multihot_w4: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.forward(
            hidden_states=hidden_states,
            source_layers=source_layers,
            current_router_probs=current_router_probs,
            prev_same_layer_router_probs=prev_same_layer_router_probs,
            prev_same_layer_top2_multihot=prev_same_layer_top2_multihot,
            recent_same_layer_expert_usage_w4=recent_same_layer_expert_usage_w4,
            recent_same_layer_expert_usage_w8=recent_same_layer_expert_usage_w8,
            prev_same_layer_router_probs_w4=prev_same_layer_router_probs_w4,
            prev_same_layer_top2_multihot_w4=prev_same_layer_top2_multihot_w4,
        )

        logits_next1 = outputs["logits_next1"]
        logits_next2 = outputs["logits_next2"]

        probs_next1 = torch.softmax(logits_next1, dim=-1)
        probs_next2 = torch.softmax(logits_next2, dim=-1)

        top3_prob_next1, top3_idx_next1 = torch.topk(probs_next1, k=3, dim=-1)
        top3_prob_next2, top3_idx_next2 = torch.topk(probs_next2, k=3, dim=-1)

        pred_top2_next1 = top3_idx_next1[:, :2]
        pred_top2_next2 = top3_idx_next2[:, :2]

        conf_next1 = {
            "confidence_top1": top3_prob_next1[:, 0],
            "confidence_top2": top3_prob_next1[:, 1],
            "confidence_sum_top2": top3_prob_next1[:, 0] + top3_prob_next1[:, 1],
            "confidence_margin_2_3": top3_prob_next1[:, 1] - top3_prob_next1[:, 2],
        }
        conf_next2 = {
            "confidence_top1": top3_prob_next2[:, 0],
            "confidence_top2": top3_prob_next2[:, 1],
            "confidence_sum_top2": top3_prob_next2[:, 0] + top3_prob_next2[:, 1],
            "confidence_margin_2_3": top3_prob_next2[:, 1] - top3_prob_next2[:, 2],
        }

        return {
            "pred_top2_next1": pred_top2_next1,
            "pred_top2_next2": pred_top2_next2,
            "pred_top3_next1": top3_idx_next1,
            "pred_top3_next2": top3_idx_next2,
            "pred_top3_prob_next1": top3_prob_next1,
            "pred_top3_prob_next2": top3_prob_next2,
            "logits_next1": logits_next1,
            "logits_next2": logits_next2,
            "confidence_next1": conf_next1,
            "confidence_next2": conf_next2,
        }

    def load_checkpoint(self, checkpoint_path: str, strict: bool = False) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
        self.load_state_dict(state_dict, strict=strict)


def _ckpt_get_bool(ckpt: Dict, key: str, default: bool) -> bool:
    if key not in ckpt:
        return default
    return bool(ckpt[key])


def build_expert_predictor(
    hidden_dim: int,
    num_experts: int,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    num_layers: int = 32,
    mlp_hidden_dim: int = 512,
    use_layer_embedding: bool = False,
    layer_embedding_dim: int = 64,
    use_current_router_probs: bool = False,
    use_layer_specific_heads: bool = False,
    use_decode_history: bool = False,
    use_prev_router_probs: bool = False,
    use_prev_top2_multihot: bool = False,
    use_recent_usage_w4: bool = False,
    use_recent_usage_w8: bool = False,
    use_prev_router_window_w4: bool = False,
    use_prev_top2_window_w4: bool = False,
) -> ExpertPredictorMLP:
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict):
            hidden_dim = int(ckpt.get("hidden_dim", hidden_dim))
            num_experts = int(ckpt.get("num_experts", num_experts))
            mlp_hidden_dim = int(ckpt.get("mlp_hidden_dim", mlp_hidden_dim))
            num_layers = int(ckpt.get("num_layers", num_layers))
            use_layer_embedding = _ckpt_get_bool(ckpt, "use_layer_embedding", use_layer_embedding)
            layer_embedding_dim = int(ckpt.get("layer_embedding_dim", layer_embedding_dim))
            use_current_router_probs = _ckpt_get_bool(
                ckpt, "use_current_router_probs", use_current_router_probs
            )
            use_layer_specific_heads = _ckpt_get_bool(
                ckpt, "use_layer_specific_heads", use_layer_specific_heads
            )
            use_decode_history = _ckpt_get_bool(ckpt, "use_decode_history", use_decode_history)
            use_prev_router_probs = _ckpt_get_bool(ckpt, "use_prev_router_probs", use_prev_router_probs)
            use_prev_top2_multihot = _ckpt_get_bool(ckpt, "use_prev_top2_multihot", use_prev_top2_multihot)
            use_recent_usage_w4 = _ckpt_get_bool(ckpt, "use_recent_usage_w4", use_recent_usage_w4)
            use_recent_usage_w8 = _ckpt_get_bool(ckpt, "use_recent_usage_w8", use_recent_usage_w8)
            use_prev_router_window_w4 = _ckpt_get_bool(ckpt, "use_prev_router_window_w4", use_prev_router_window_w4)
            use_prev_top2_window_w4 = _ckpt_get_bool(ckpt, "use_prev_top2_window_w4", use_prev_top2_window_w4)

    predictor = ExpertPredictorMLP(
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        mlp_hidden_dim=mlp_hidden_dim,
        num_layers=num_layers,
        use_layer_embedding=use_layer_embedding,
        layer_embedding_dim=layer_embedding_dim,
        use_current_router_probs=use_current_router_probs,
        use_layer_specific_heads=use_layer_specific_heads,
        use_decode_history=use_decode_history,
        use_prev_router_probs=use_prev_router_probs,
        use_prev_top2_multihot=use_prev_top2_multihot,
        use_recent_usage_w4=use_recent_usage_w4,
        use_recent_usage_w8=use_recent_usage_w8,
        use_prev_router_window_w4=use_prev_router_window_w4,
        use_prev_top2_window_w4=use_prev_top2_window_w4,
    )

    if checkpoint_path:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Predictor checkpoint not found: {ckpt_path}")
        predictor.load_checkpoint(str(ckpt_path), strict=False)

    predictor.eval()
    if device is not None:
        predictor = predictor.to(device)
    return predictor
