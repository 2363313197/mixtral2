from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple

import torch


@dataclass
class _DecodeSourceSample:
    sample_id: int
    prompt_id: str
    source_layer: int
    decode_step_idx: int
    token_idx: int
    hidden_state: torch.Tensor
    current_router_probs: torch.Tensor
    label_next1: Optional[torch.Tensor] = None
    label_next2: Optional[torch.Tensor] = None
    future_router_probs_next1: Optional[torch.Tensor] = None
    future_router_probs_next2: Optional[torch.Tensor] = None
    prev_same_layer_router_probs: Optional[torch.Tensor] = None
    prev_same_layer_top2_multihot: Optional[torch.Tensor] = None
    recent_same_layer_expert_usage_w4: Optional[torch.Tensor] = None
    recent_same_layer_expert_usage_w8: Optional[torch.Tensor] = None
    prev_same_layer_router_probs_w4: Optional[torch.Tensor] = None
    prev_same_layer_top2_multihot_w4: Optional[torch.Tensor] = None


class DecodePredictorDatasetCollector:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.current_prompt_id = "unknown"
        self._next_sample_id = 0
        self._decode_step_idx = -1

        self._samples: Dict[int, _DecodeSourceSample] = {}
        self._pending_by_target: DefaultDict[int, List[Tuple[int, int]]] = defaultdict(list)

        self._hidden_states: List[torch.Tensor] = []
        self._source_layers: List[torch.Tensor] = []
        self._decode_step_indices: List[torch.Tensor] = []
        self._token_indices: List[torch.Tensor] = []
        self._current_router_probs: List[torch.Tensor] = []
        self._future_router_probs_next1: List[torch.Tensor] = []
        self._future_router_probs_next2: List[torch.Tensor] = []
        self._label_next1: List[torch.Tensor] = []
        self._label_next2: List[torch.Tensor] = []
        self._prev_same_layer_router_probs: List[torch.Tensor] = []
        self._prev_same_layer_top2_multihot: List[torch.Tensor] = []
        self._recent_same_layer_expert_usage_w4: List[torch.Tensor] = []
        self._recent_same_layer_expert_usage_w8: List[torch.Tensor] = []
        self._prev_same_layer_router_probs_w4: List[torch.Tensor] = []
        self._prev_same_layer_top2_multihot_w4: List[torch.Tensor] = []

        # key: (prompt_id, layer), value: deque[{router_probs, top2_multihot}] maxlen<=8
        self._history_by_prompt_layer: DefaultDict[Tuple[str, int], deque] = defaultdict(deque)

    def start_prompt(self, prompt_id: str) -> None:
        self.current_prompt_id = prompt_id
        self._decode_step_idx = -1
        # isolate history by prompt id
        keys_to_drop = [k for k in self._history_by_prompt_layer.keys() if k[0] == prompt_id]
        for k in keys_to_drop:
            del self._history_by_prompt_layer[k]

    def on_new_decode_step(self) -> None:
        self._decode_step_idx += 1

    @torch.inference_mode()
    def record_source_hidden(
        self,
        source_layer_idx: int,
        hidden_states: torch.Tensor,
        current_router_probs: torch.Tensor,
    ) -> None:
        # decode only: seq_len == 1
        if source_layer_idx + 2 >= self.num_layers:
            return

        if hidden_states.dim() == 3:
            flat = hidden_states.reshape(-1, hidden_states.size(-1))
        elif hidden_states.dim() == 2:
            flat = hidden_states
        else:
            raise ValueError(f"Unsupported hidden_states rank: {hidden_states.dim()}")

        if flat.size(0) <= 0 or current_router_probs.size(0) <= 0:
            return

        hs = flat[0].detach().to(device="cpu", dtype=torch.float16)
        rp = current_router_probs[0].detach().to(device="cpu", dtype=torch.float16)
        num_experts = int(rp.numel())

        hist_key = (self.current_prompt_id, int(source_layer_idx))
        hist = self._history_by_prompt_layer.get(hist_key, deque())

        if len(hist) > 0:
            prev_rp = hist[-1]["router_probs"].clone()
            prev_top2_mh = hist[-1]["top2_multihot"].clone()
        else:
            prev_rp = torch.zeros((num_experts,), dtype=torch.float16)
            prev_top2_mh = torch.zeros((num_experts,), dtype=torch.float16)

        recent_w4 = torch.zeros((num_experts,), dtype=torch.float16)
        recent_w8 = torch.zeros((num_experts,), dtype=torch.float16)
        prev_rp_w4 = torch.zeros((4, num_experts), dtype=torch.float16)
        prev_t2_w4 = torch.zeros((4, num_experts), dtype=torch.float16)
        if len(hist) > 0:
            hlist = list(hist)
            used_w4 = hlist[-4:]
            offset = 4 - len(used_w4)
            for i, row in enumerate(used_w4):
                prev_rp_w4[offset + i].copy_(row['router_probs'].to(torch.float16))
                prev_t2_w4[offset + i].copy_(row['top2_multihot'].to(torch.float16))
            for win, out in [(4, recent_w4), (8, recent_w8)]:
                used = hlist[-win:]
                if used:
                    acc = torch.zeros((num_experts,), dtype=torch.float32)
                    for row in used:
                        acc += row["top2_multihot"].to(torch.float32)
                    acc /= float(len(used))
                    out.copy_(acc.to(torch.float16))

        sid = self._next_sample_id
        self._next_sample_id += 1

        sample = _DecodeSourceSample(
            sample_id=sid,
            prompt_id=self.current_prompt_id,
            source_layer=source_layer_idx,
            decode_step_idx=max(0, self._decode_step_idx),
            token_idx=max(0, self._decode_step_idx),
            hidden_state=hs,
            current_router_probs=rp,
            prev_same_layer_router_probs=prev_rp,
            prev_same_layer_top2_multihot=prev_top2_mh,
            recent_same_layer_expert_usage_w4=recent_w4,
            recent_same_layer_expert_usage_w8=recent_w8,
            prev_same_layer_router_probs_w4=prev_rp_w4,
            prev_same_layer_top2_multihot_w4=prev_t2_w4,
        )
        self._samples[sid] = sample
        self._pending_by_target[source_layer_idx + 1].append((sid, 1))
        self._pending_by_target[source_layer_idx + 2].append((sid, 2))

    @torch.inference_mode()
    def consume_real_top2(
        self,
        target_layer_idx: int,
        real_top2: torch.Tensor,
        target_router_probs: torch.Tensor,
    ) -> None:
        pending = self._pending_by_target.pop(target_layer_idx, [])

        real_cpu = real_top2.detach().to(device="cpu", dtype=torch.int64)
        probs_cpu = target_router_probs.detach().to(device="cpu", dtype=torch.float16)
        if real_cpu.size(0) <= 0 or probs_cpu.size(0) <= 0:
            return

        labels = real_cpu[0, :2]
        probs = probs_cpu[0]
        num_experts = int(probs.numel())
        top2_multihot = torch.zeros((num_experts,), dtype=torch.float16)
        top2_multihot.scatter_(0, labels.to(dtype=torch.long), 1.0)

        hist_key = (self.current_prompt_id, int(target_layer_idx))
        hist = self._history_by_prompt_layer[hist_key]
        hist.append({"router_probs": probs.clone(), "top2_multihot": top2_multihot.clone()})
        if len(hist) > 8:
            hist.popleft()

        if not pending:
            return

        for sid, dist in pending:
            sample = self._samples.get(sid)
            if sample is None:
                continue
            if dist == 1:
                sample.label_next1 = labels.clone()
                sample.future_router_probs_next1 = probs.clone()
            else:
                sample.label_next2 = labels.clone()
                sample.future_router_probs_next2 = probs.clone()
            self._try_finalize_sample(sid)

    def _try_finalize_sample(self, sid: int) -> None:
        s = self._samples.get(sid)
        if s is None:
            return
        if (
            s.label_next1 is None
            or s.label_next2 is None
            or s.future_router_probs_next1 is None
            or s.future_router_probs_next2 is None
        ):
            return

        self._hidden_states.append(s.hidden_state.unsqueeze(0))
        self._source_layers.append(torch.tensor([s.source_layer], dtype=torch.int16))
        self._decode_step_indices.append(torch.tensor([s.decode_step_idx], dtype=torch.int32))
        self._token_indices.append(torch.tensor([s.token_idx], dtype=torch.int32))
        self._current_router_probs.append(s.current_router_probs.unsqueeze(0))
        self._future_router_probs_next1.append(s.future_router_probs_next1.unsqueeze(0))
        self._future_router_probs_next2.append(s.future_router_probs_next2.unsqueeze(0))
        self._label_next1.append(s.label_next1.unsqueeze(0).to(dtype=torch.int16))
        self._label_next2.append(s.label_next2.unsqueeze(0).to(dtype=torch.int16))
        self._prev_same_layer_router_probs.append(s.prev_same_layer_router_probs.unsqueeze(0))
        self._prev_same_layer_top2_multihot.append(s.prev_same_layer_top2_multihot.unsqueeze(0))
        self._recent_same_layer_expert_usage_w4.append(s.recent_same_layer_expert_usage_w4.unsqueeze(0))
        self._recent_same_layer_expert_usage_w8.append(s.recent_same_layer_expert_usage_w8.unsqueeze(0))
        self._prev_same_layer_router_probs_w4.append(s.prev_same_layer_router_probs_w4.unsqueeze(0))
        self._prev_same_layer_top2_multihot_w4.append(s.prev_same_layer_top2_multihot_w4.unsqueeze(0))
        del self._samples[sid]

    def _build_dataset(self) -> Dict[str, torch.Tensor]:
        if not self._hidden_states:
            return {
                "hidden_states": torch.empty((0, 0), dtype=torch.float16),
                "source_layers": torch.empty((0,), dtype=torch.int16),
                "decode_step_indices": torch.empty((0,), dtype=torch.int32),
                "token_indices": torch.empty((0,), dtype=torch.int32),
                "current_router_probs": torch.empty((0, 0), dtype=torch.float16),
                "future_router_probs_next1": torch.empty((0, 0), dtype=torch.float16),
                "future_router_probs_next2": torch.empty((0, 0), dtype=torch.float16),
                "label_next1": torch.empty((0, 2), dtype=torch.int16),
                "label_next2": torch.empty((0, 2), dtype=torch.int16),
                "prev_same_layer_router_probs": torch.empty((0, 0), dtype=torch.float16),
                "prev_same_layer_top2_multihot": torch.empty((0, 0), dtype=torch.float16),
                "recent_same_layer_expert_usage_w4": torch.empty((0, 0), dtype=torch.float16),
                "recent_same_layer_expert_usage_w8": torch.empty((0, 0), dtype=torch.float16),
                "prev_same_layer_router_probs_w4": torch.empty((0, 4, 0), dtype=torch.float16),
                "prev_same_layer_top2_multihot_w4": torch.empty((0, 4, 0), dtype=torch.float16),
            }
        return {
            "hidden_states": torch.cat(self._hidden_states, dim=0),
            "source_layers": torch.cat(self._source_layers, dim=0),
            "decode_step_indices": torch.cat(self._decode_step_indices, dim=0),
            "token_indices": torch.cat(self._token_indices, dim=0),
            "current_router_probs": torch.cat(self._current_router_probs, dim=0),
            "future_router_probs_next1": torch.cat(self._future_router_probs_next1, dim=0),
            "future_router_probs_next2": torch.cat(self._future_router_probs_next2, dim=0),
            "label_next1": torch.cat(self._label_next1, dim=0),
            "label_next2": torch.cat(self._label_next2, dim=0),
            "prev_same_layer_router_probs": torch.cat(self._prev_same_layer_router_probs, dim=0),
            "prev_same_layer_top2_multihot": torch.cat(self._prev_same_layer_top2_multihot, dim=0),
            "recent_same_layer_expert_usage_w4": torch.cat(self._recent_same_layer_expert_usage_w4, dim=0),
            "recent_same_layer_expert_usage_w8": torch.cat(self._recent_same_layer_expert_usage_w8, dim=0),
            "prev_same_layer_router_probs_w4": torch.cat(self._prev_same_layer_router_probs_w4, dim=0),
            "prev_same_layer_top2_multihot_w4": torch.cat(self._prev_same_layer_top2_multihot_w4, dim=0),
        }

    def save(self, dataset_path: Path) -> Dict[str, torch.Tensor]:
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        data = self._build_dataset()
        torch.save(data, str(dataset_path))
        return data

    @staticmethod
    def print_summary(data: Dict[str, torch.Tensor]) -> None:
        hs = data["hidden_states"]
        sl = data["source_layers"]
        ds = data["decode_step_indices"]
        l1 = data["label_next1"]
        l2 = data["label_next2"]
        cr = data["current_router_probs"]
        fr1 = data["future_router_probs_next1"]
        fr2 = data["future_router_probs_next2"]
        ppr = data["prev_same_layer_router_probs"]
        pt2 = data["prev_same_layer_top2_multihot"]
        rw4 = data["recent_same_layer_expert_usage_w4"]
        rw8 = data["recent_same_layer_expert_usage_w8"]
        pprw4 = data["prev_same_layer_router_probs_w4"]
        pt2w4 = data["prev_same_layer_top2_multihot_w4"]

        print("[decode predictor dataset summary]")
        print(f"num_samples = {int(hs.size(0))}")
        print(f"hidden_dim = {int(hs.size(1)) if hs.dim()==2 and hs.size(0)>0 else 0}")
        print(f"source_layer_distribution = {dict(sorted(Counter(sl.tolist()).items()))}")
        print(f"decode_step_idx_distribution = {dict(sorted(Counter(ds.tolist()).items()))}")
        print(f"next1_label_distribution = {dict(sorted(Counter(l1.reshape(-1).tolist()).items()))}")
        print(f"next2_label_distribution = {dict(sorted(Counter(l2.reshape(-1).tolist()).items()))}")
        print(f"current_router_probs_shape = {tuple(cr.shape)}")
        print(f"future_router_probs_next1_shape = {tuple(fr1.shape)}")
        print(f"future_router_probs_next2_shape = {tuple(fr2.shape)}")
        print(f"prev_same_layer_router_probs_shape = {tuple(ppr.shape)}")
        print(f"prev_same_layer_top2_multihot_shape = {tuple(pt2.shape)}")
        print(f"recent_same_layer_expert_usage_w4_shape = {tuple(rw4.shape)}")
        print(f"recent_same_layer_expert_usage_w8_shape = {tuple(rw8.shape)}")
        print(f"prev_same_layer_router_probs_w4_shape = {tuple(pprw4.shape)}")
        print(f"prev_same_layer_top2_multihot_w4_shape = {tuple(pt2w4.shape)}")
