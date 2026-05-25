from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Optional

import torch


DEFAULT_LOG_PATH = "/root/autodl-tmp/mixtral-offloading-logs/routing_trace.jsonl"


def _env_flag(name: str, default: str = "0") -> bool:
    value = os.environ.get(name, default).strip().lower()
    return value in {"1", "true", "yes", "on"}


@dataclass
class RoutingLogState:
    enabled: bool
    run_id: str
    log_path: str
    step_id: int = -1


class RoutingLogger:
    def __init__(self) -> None:
        enabled = _env_flag("ENABLE_ROUTING_LOG", "0")
        log_path = os.environ.get("ROUTING_LOG_PATH", DEFAULT_LOG_PATH)
        file_mode = os.environ.get("ROUTING_LOG_FILE_MODE", "a").strip().lower()
        run_id = os.environ.get("ROUTING_RUN_ID", f"{int(time.time())}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        self.state = RoutingLogState(enabled=enabled, run_id=run_id, log_path=log_path)
        self._lock = Lock()
        self._fh = None

        if not enabled:
            return

        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if file_mode not in {"a", "w"}:
            file_mode = "a"
        self._fh = path.open(file_mode, encoding="utf-8")

    @property
    def enabled(self) -> bool:
        return self.state.enabled

    def _next_step_if_needed(self, layer_id: int) -> int:
        # Mixtral blocks run in layer order; use layer 0 as forward-step boundary.
        if layer_id == 0:
            self.state.step_id += 1
        return self.state.step_id

    @torch.inference_mode()
    def log_topk(
        self,
        layer_id: int,
        sequence_length: int,
        selected_experts: torch.Tensor,
        top_k_scores: torch.Tensor,
    ) -> None:
        if not self.enabled or self._fh is None:
            return

        step_id = self._next_step_if_needed(layer_id)

        experts_cpu = selected_experts.detach().to("cpu")
        scores_cpu = top_k_scores.detach().to("cpu", dtype=torch.float32)

        num_tokens = experts_cpu.shape[0]
        for token_flat_idx in range(num_tokens):
            token_position = token_flat_idx % sequence_length
            row = {
                "run_id": self.state.run_id,
                "step_id": int(step_id),
                "layer_id": int(layer_id),
                "token_position": int(token_position),
                "top_k_expert_ids": [int(x) for x in experts_cpu[token_flat_idx].tolist()],
                "top_k_router_scores": [float(x) for x in scores_cpu[token_flat_idx].tolist()],
            }
            self._fh.write(json.dumps(row, ensure_ascii=True) + "\n")

        self._fh.flush()


_LOGGER: Optional[RoutingLogger] = None


def get_routing_logger() -> RoutingLogger:
    global _LOGGER
    if _LOGGER is None:
        _LOGGER = RoutingLogger()
    return _LOGGER


def reset_routing_logger() -> None:
    global _LOGGER
    if _LOGGER is not None and _LOGGER._fh is not None:
        try:
            _LOGGER._fh.close()
        except Exception:
            pass
    _LOGGER = None
