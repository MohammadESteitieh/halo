"""Persistent per-agent MoE router perturbation hooks and top-k expert Jaccard telemetry.

Supports both ``transformers`` 5.x tuple-returning routers
``(router_logits, routing_weights, selected_experts)`` (e.g. ``Qwen3MoeTopKRouter`` /
``Qwen3VLMoeTextTopKRouter``) and raw logit-tensor ``nn.Linear`` router gates.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

PerturbationMode = Literal["none", "gaussian_bias", "expert_dropout"]


@dataclass(frozen=True, slots=True)
class RoutingPerturbationConfig:
    """Configuration for a single swarm agent's persistent MoE routing perturbation."""

    mode: PerturbationMode = "none"
    sigma_route: float = 0.0
    drop_rate: float = 0.0
    selection_only: bool = True
    agent_seed: int = 0
    record_max_tokens: int = 33

    def __post_init__(self) -> None:
        if self.mode not in ("none", "gaussian_bias", "expert_dropout"):
            raise ValueError(f"Unsupported perturbation mode: {self.mode!r}")
        if not math.isfinite(self.sigma_route) or self.sigma_route < 0.0:
            raise ValueError(f"sigma_route must be finite and >= 0, got {self.sigma_route!r}")
        if not math.isfinite(self.drop_rate) or not (0.0 <= self.drop_rate < 1.0):
            raise ValueError(f"drop_rate must be in [0, 1), got {self.drop_rate!r}")
        if self.record_max_tokens < 0:
            raise ValueError(f"record_max_tokens must be >= 0, got {self.record_max_tokens!r}")

    @property
    def is_active(self) -> bool:
        if self.mode == "gaussian_bias":
            return self.sigma_route > 0.0
        if self.mode == "expert_dropout":
            return self.drop_rate > 0.0
        return False


@dataclass(frozen=True, slots=True)
class DiscoveredRouter:
    """Metadata for one discovered MoE router gate module."""

    layer_idx: int
    module_name: str
    module: nn.Module
    num_experts: int
    top_k: int
    norm_topk_prob: bool


def compute_agent_layer_seed(
    *,
    split: str,
    scene_id: str,
    arm_id: str,
    agent_idx: int,
    layer_idx: int = 0,
) -> int:
    """Derive a deterministic 63-bit integer seed for persistent per-agent routing."""
    payload = f"moe_route:{split}:{scene_id}:{arm_id}:{agent_idx}:{layer_idx}"
    digest = hashlib.sha256(payload.encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _infer_num_experts(gate: nn.Module, parent: nn.Module | None, model_cfg: Any) -> int | None:
    for obj in (gate, parent, model_cfg):
        if obj is None:
            continue
        for attr in ("num_experts", "n_routed_experts", "num_local_experts", "out_features"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val > 1:
                return val
    weight = getattr(gate, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2 and weight.shape[0] > 1:
        return int(weight.shape[0])
    return None


def _infer_top_k(gate: nn.Module, parent: nn.Module | None, model_cfg: Any) -> int:
    for obj in (gate, parent, model_cfg):
        if obj is None:
            continue
        for attr in ("top_k", "num_experts_per_tok", "experts_per_token"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 1:
                return val
    return 8


def _infer_norm_topk_prob(gate: nn.Module, parent: nn.Module | None, model_cfg: Any) -> bool:
    for obj in (gate, parent, model_cfg):
        if obj is None:
            continue
        val = getattr(obj, "norm_topk_prob", None)
        if isinstance(val, bool):
            return val
    return False


def _resolve_text_config(model: nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    get_text = getattr(cfg, "get_text_config", None)
    if callable(get_text):
        try:
            return get_text()
        except Exception:
            return cfg
    return getattr(cfg, "text_config", cfg)


def discover_moe_routers(model: nn.Module) -> list[DiscoveredRouter]:
    """Discover MoE router gate modules in layer order without modifying model weights."""
    text_cfg = _resolve_text_config(model)
    routers: list[DiscoveredRouter] = []
    seen_ids: set[int] = set()

    for name, module in model.named_modules():
        cls_name = type(module).__name__
        gate: nn.Module | None = None
        gate_name = name
        parent: nn.Module | None = None

        if "TopKRouter" in cls_name or cls_name.endswith("Router"):
            gate = module
            gate_name = name
        elif ("SparseMoeBlock" in cls_name or "MoE" in cls_name) and isinstance(
            getattr(module, "gate", None), nn.Module
        ):
            gate = module.gate
            gate_name = f"{name}.gate" if name else "gate"
            parent = module

        if gate is None or id(gate) in seen_ids:
            continue

        num_experts = _infer_num_experts(gate, parent, text_cfg)
        if num_experts is None or num_experts < 2:
            continue

        top_k = _infer_top_k(gate, parent, text_cfg)
        norm_topk_prob = _infer_norm_topk_prob(gate, parent, text_cfg)
        seen_ids.add(id(gate))
        routers.append(
            DiscoveredRouter(
                layer_idx=len(routers),
                module_name=gate_name,
                module=gate,
                num_experts=num_experts,
                top_k=min(top_k, num_experts),
                norm_topk_prob=norm_topk_prob,
            )
        )

    return routers


def _sample_persistent_bias(num_experts: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & ((1 << 63) - 1))
    return torch.randn(num_experts, generator=gen, dtype=torch.float32)


def _sample_persistent_drop_mask(num_experts: int, top_k: int, drop_rate: float, seed: int) -> torch.Tensor:
    max_drop = max(0, num_experts - top_k)
    num_drop = min(max_drop, int(math.floor(drop_rate * num_experts)))
    mask = torch.zeros(num_experts, dtype=torch.bool)
    if num_drop <= 0:
        return mask
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & ((1 << 63) - 1))
    perm = torch.randperm(num_experts, generator=gen)
    mask[perm[:num_drop]] = True
    return mask


class MoERoutingHookManager:
    """Context manager applying persistent per-agent MoE routing perturbations and recording traces."""

    def __init__(
        self,
        model: nn.Module,
        config: RoutingPerturbationConfig,
        *,
        routers: Sequence[DiscoveredRouter] | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.routers = list(routers) if routers is not None else discover_moe_routers(model)
        if not self.routers:
            raise ValueError("No MoE router modules discovered on the supplied model.")

        self._handles: list[Any] = []
        self._bias_cache: dict[int, torch.Tensor] = {}
        self._mask_cache: dict[int, torch.Tensor] = {}
        self._device_cache: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
        self._mask_device_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._recorded_experts: dict[int, list[list[int]]] = {r.layer_idx: [] for r in self.routers}
        self._router_api_kinds: set[str] = set()
        self._effective_selection_only: bool | None = None

        for r in self.routers:
            layer_seed = self._derive_layer_seed(r.layer_idx)
            if self.config.mode == "gaussian_bias" and self.config.sigma_route > 0.0:
                self._bias_cache[r.layer_idx] = _sample_persistent_bias(r.num_experts, layer_seed)
            elif self.config.mode == "expert_dropout" and self.config.drop_rate > 0.0:
                self._mask_cache[r.layer_idx] = _sample_persistent_drop_mask(
                    r.num_experts, r.top_k, self.config.drop_rate, layer_seed
                )

    def _derive_layer_seed(self, layer_idx: int) -> int:
        payload = f"{self.config.agent_seed}:{layer_idx}".encode()
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)

    def _get_bias_on(self, layer_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (layer_idx, device, dtype)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = self._bias_cache[layer_idx].to(device=device, dtype=dtype)
            self._device_cache[key] = cached
        return cached

    def _get_mask_on(self, layer_idx: int, device: torch.device) -> torch.Tensor:
        key = (layer_idx, device)
        cached = self._mask_device_cache.get(key)
        if cached is None:
            cached = self._mask_cache[layer_idx].to(device=device)
            self._mask_device_cache[key] = cached
        return cached

    def _perturb_logits(self, logits: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if not self.config.is_active:
            return logits
        if self.config.mode == "gaussian_bias":
            bias = self._get_bias_on(layer_idx, logits.device, torch.float32)
            logits_f = logits.float()
            scale = logits_f.std(dim=-1, keepdim=True, unbiased=False) + 1e-6
            return (logits_f + (self.config.sigma_route * scale) * bias).to(dtype=logits.dtype)
        if self.config.mode == "expert_dropout":
            mask = self._get_mask_on(layer_idx, logits.device)
            return logits.masked_fill(mask, float("-inf"))
        return logits

    def _record_step(self, layer_idx: int, selected_experts: torch.Tensor) -> None:
        max_toks = self.config.record_max_tokens
        if max_toks <= 0:
            return
        bucket = self._recorded_experts[layer_idx]
        if len(bucket) >= max_toks:
            return
        # Record the last token of each forward call: final prompt token on prefill, then each decode step.
        flat = selected_experts.detach()
        if flat.ndim == 3:
            last_tok = flat[0, -1]
        elif flat.ndim == 2:
            last_tok = flat[-1]
        else:
            last_tok = flat.reshape(-1)
        bucket.append([int(x) for x in last_tok.to("cpu").tolist()])

    def _make_hook(self, router: DiscoveredRouter):
        def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            # transformers 5.x TopKRouter returns (router_logits, routing_weights, selected_experts)
            if isinstance(output, tuple) and len(output) == 3 and all(isinstance(t, torch.Tensor) for t in output):
                self._router_api_kinds.add("tuple_topk_router")
                router_logits, routing_weights, selected_experts = output
                if not self.config.is_active:
                    self._effective_selection_only = self.config.selection_only
                    self._record_step(router.layer_idx, selected_experts)
                    return output

                perturbed = self._perturb_logits(router_logits, router.layer_idx)
                top_k = selected_experts.shape[-1]
                new_experts = torch.topk(perturbed.float(), k=top_k, dim=-1).indices.to(dtype=selected_experts.dtype)

                weight_source = router_logits.float() if self.config.selection_only else perturbed.float()
                probs = F.softmax(weight_source, dim=-1)
                new_weights = probs.gather(-1, new_experts.long())
                if router.norm_topk_prob:
                    new_weights = new_weights / new_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                new_weights = new_weights.to(dtype=routing_weights.dtype)

                self._effective_selection_only = self.config.selection_only
                self._record_step(router.layer_idx, new_experts)
                return (router_logits, new_weights, new_experts)

            # Older / linear gate returning raw router_logits tensor
            if isinstance(output, torch.Tensor):
                self._router_api_kinds.add("tensor_logits_gate")
                perturbed = self._perturb_logits(output, router.layer_idx)
                selected = torch.topk(perturbed.float(), k=router.top_k, dim=-1).indices
                self._effective_selection_only = False
                self._record_step(router.layer_idx, selected)
                return perturbed if self.config.is_active else output

            return output

        return _hook

    def __enter__(self) -> MoERoutingHookManager:
        for r in self.routers:
            self._handles.append(r.module.register_forward_hook(self._make_hook(r)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def get_expert_trace(self) -> dict[str, list[list[int]]]:
        """Return recorded top-k expert selections keyed by string layer index."""
        return {str(layer_idx): [list(tok) for tok in toks] for layer_idx, toks in self._recorded_experts.items()}

    def get_telemetry_metadata(self) -> dict[str, Any]:
        return {
            "num_routers": len(self.routers),
            "num_experts": self.routers[0].num_experts,
            "top_k": self.routers[0].top_k,
            "router_api_kinds": sorted(self._router_api_kinds),
            "requested_selection_only": self.config.selection_only,
            "effective_selection_only": self._effective_selection_only,
        }


def compute_expert_jaccard_distance(
    trace_a: Mapping[str, Sequence[Sequence[int]]],
    trace_b: Mapping[str, Sequence[Sequence[int]]],
) -> float:
    """Compute mean top-k expert Jaccard distance ``1 - |A∩B|/|A∪B|`` across shared layers & tokens."""
    common_layers = sorted(set(trace_a.keys()) & set(trace_b.keys()), key=lambda k: int(k))
    if not common_layers:
        return math.nan

    layer_dists: list[float] = []
    for layer_key in common_layers:
        seq_a = trace_a[layer_key]
        seq_b = trace_b[layer_key]
        n_tok = min(len(seq_a), len(seq_b))
        if n_tok == 0:
            continue
        tok_dists: list[float] = []
        for idx in range(n_tok):
            set_a = {int(x) for x in seq_a[idx]}
            set_b = {int(x) for x in seq_b[idx]}
            union = len(set_a | set_b)
            if union == 0:
                continue
            tok_dists.append(1.0 - (len(set_a & set_b) / union))
        if tok_dists:
            layer_dists.append(sum(tok_dists) / len(tok_dists))

    return float(sum(layer_dists) / len(layer_dists)) if layer_dists else math.nan


def mean_pairwise_jaccard(traces: Sequence[Mapping[str, Sequence[Sequence[int]]]]) -> float:
    """Compute mean pairwise expert Jaccard distance across all distinct agent pairs."""
    if len(traces) < 2:
        return 0.0
    dists: list[float] = []
    for i in range(len(traces)):
        for j in range(i + 1, len(traces)):
            d = compute_expert_jaccard_distance(traces[i], traces[j])
            if math.isfinite(d):
                dists.append(d)
    return float(sum(dists) / len(dists)) if dists else math.nan
