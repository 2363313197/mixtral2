from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional

import torch


@dataclass
class _SourceSample:
    sample_id: int
    prompt_id: str
    source_layer: int
    hidden_states: torch.Tensor
    token_indices: torch.Tensor
    current_router_probs: torch.Tensor
    label_next1: Optional[torch.Tensor] = None
    label_next2: Optional[torch.Tensor] = None
    future_router_probs_next1: Optional[torch.Tensor] = None
    future_router_probs_next2: Optional[torch.Tensor] = None


class PrefillPredictorDatasetCollector:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.current_prompt_id = "unknown"
        self._next_sample_id = 0

        self._samples: Dict[int, _SourceSample] = {}
        self._pending_by_target: DefaultDict[int, List[tuple[int, int]]] = defaultdict(list)

        self._hidden_states: List[torch.Tensor] = []
        self._source_layers: List[torch.Tensor] = []
        self._token_indices: List[torch.Tensor] = []
        self._current_router_probs: List[torch.Tensor] = []
        self._future_router_probs_next1: List[torch.Tensor] = []
        self._future_router_probs_next2: List[torch.Tensor] = []
        self._label_next1: List[torch.Tensor] = []
        self._label_next2: List[torch.Tensor] = []

    def start_prompt(self, prompt_id: str) -> None:
        self.current_prompt_id = prompt_id

    @torch.inference_mode()
    def record_source_hidden(
        self,
        source_layer_idx: int,
        hidden_states: torch.Tensor,
        current_router_probs: torch.Tensor,
    ) -> None:
        if source_layer_idx + 2 >= self.num_layers:
            return

        if hidden_states.dim() == 3:
            flat = hidden_states.reshape(-1, hidden_states.size(-1))
        elif hidden_states.dim() == 2:
            flat = hidden_states
        else:
            raise ValueError(f"Unsupported hidden_states rank: {hidden_states.dim()}")

        flat_cpu = flat.detach().to(device="cpu", dtype=torch.float16)
        router_cpu = current_router_probs.detach().to(device="cpu", dtype=torch.float16)
        n = min(flat_cpu.size(0), router_cpu.size(0))
        if n <= 0:
            return

        sid = self._next_sample_id
        self._next_sample_id += 1
        self._samples[sid] = _SourceSample(
            sample_id=sid,
            prompt_id=self.current_prompt_id,
            source_layer=source_layer_idx,
            hidden_states=flat_cpu[:n],
            token_indices=torch.arange(n, dtype=torch.int32),
            current_router_probs=router_cpu[:n],
        )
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
        if not pending:
            return

        real_cpu = real_top2.detach().to(device="cpu", dtype=torch.int64)
        probs_cpu = target_router_probs.detach().to(device="cpu", dtype=torch.float16)

        for sid, dist in pending:
            sample = self._samples.get(sid)
            if sample is None:
                continue
            n = min(sample.hidden_states.size(0), real_cpu.size(0), probs_cpu.size(0))
            if n <= 0:
                continue
            labels = real_cpu[:n, :2]
            probs = probs_cpu[:n]
            if dist == 1:
                sample.label_next1 = labels
                sample.future_router_probs_next1 = probs
            else:
                sample.label_next2 = labels
                sample.future_router_probs_next2 = probs
            self._try_finalize_sample(sid)

    def _try_finalize_sample(self, sid: int) -> None:
        sample = self._samples.get(sid)
        if sample is None:
            return
        if (
            sample.label_next1 is None
            or sample.label_next2 is None
            or sample.future_router_probs_next1 is None
            or sample.future_router_probs_next2 is None
        ):
            return

        n = min(
            sample.hidden_states.size(0),
            sample.current_router_probs.size(0),
            sample.future_router_probs_next1.size(0),
            sample.future_router_probs_next2.size(0),
            sample.label_next1.size(0),
            sample.label_next2.size(0),
        )
        if n <= 0:
            del self._samples[sid]
            return

        self._hidden_states.append(sample.hidden_states[:n])
        self._source_layers.append(torch.full((n,), sample.source_layer, dtype=torch.int16))
        self._token_indices.append(sample.token_indices[:n])
        self._current_router_probs.append(sample.current_router_probs[:n])
        self._future_router_probs_next1.append(sample.future_router_probs_next1[:n])
        self._future_router_probs_next2.append(sample.future_router_probs_next2[:n])
        self._label_next1.append(sample.label_next1[:n].to(dtype=torch.int16))
        self._label_next2.append(sample.label_next2[:n].to(dtype=torch.int16))
        del self._samples[sid]

    def _build_dataset(self) -> Dict[str, torch.Tensor]:
        if not self._hidden_states:
            return {
                "hidden_states": torch.empty((0, 0), dtype=torch.float16),
                "source_layers": torch.empty((0,), dtype=torch.int16),
                "token_indices": torch.empty((0,), dtype=torch.int32),
                "current_router_probs": torch.empty((0, 0), dtype=torch.float16),
                "future_router_probs_next1": torch.empty((0, 0), dtype=torch.float16),
                "future_router_probs_next2": torch.empty((0, 0), dtype=torch.float16),
                "label_next1": torch.empty((0, 2), dtype=torch.int16),
                "label_next2": torch.empty((0, 2), dtype=torch.int16),
            }
        return {
            "hidden_states": torch.cat(self._hidden_states, dim=0),
            "source_layers": torch.cat(self._source_layers, dim=0),
            "token_indices": torch.cat(self._token_indices, dim=0),
            "current_router_probs": torch.cat(self._current_router_probs, dim=0),
            "future_router_probs_next1": torch.cat(self._future_router_probs_next1, dim=0),
            "future_router_probs_next2": torch.cat(self._future_router_probs_next2, dim=0),
            "label_next1": torch.cat(self._label_next1, dim=0),
            "label_next2": torch.cat(self._label_next2, dim=0),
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
        l1 = data["label_next1"]
        l2 = data["label_next2"]
        cr = data["current_router_probs"]
        fr1 = data["future_router_probs_next1"]
        fr2 = data["future_router_probs_next2"]

        print("[prefill predictor dataset summary]")
        print(f"num_samples = {int(hs.size(0))}")
        print(f"hidden_dim = {int(hs.size(1)) if hs.dim()==2 and hs.size(0)>0 else 0}")
        print(f"source_layer_distribution = {dict(sorted(Counter(sl.tolist()).items()))}")
        print(f"next1_label_distribution = {dict(sorted(Counter(l1.reshape(-1).tolist()).items()))}")
        print(f"next2_label_distribution = {dict(sorted(Counter(l2.reshape(-1).tolist()).items()))}")
        print(f"current_router_probs_shape = {tuple(cr.shape)}")
        print(f"future_router_probs_next1_shape = {tuple(fr1.shape)}")
        print(f"future_router_probs_next2_shape = {tuple(fr2.shape)}")
