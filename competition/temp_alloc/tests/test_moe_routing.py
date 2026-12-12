"""Unit and end-to-end synthetic tests for MoE routing perturbation hooks and Go/No-Go analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from competition.temp_alloc.moe_routing.analysis import evaluate_pilot_records, render_pilot_markdown
from competition.temp_alloc.moe_routing.router_hook import (
    MoERoutingHookManager,
    RoutingPerturbationConfig,
    compute_agent_layer_seed,
    compute_expert_jaccard_distance,
    discover_moe_routers,
    mean_pairwise_jaccard,
)
from competition.temp_alloc.moe_routing.run_pilot import (
    _build_arm_specs,
    build_strategy_vlm_prompt,
    load_pilot_scenes,
    parse_args,
    parse_vlm_response,
)


class _DummyTopKRouter(nn.Module):
    """Mimics transformers 5.x Qwen3MoeTopKRouter / Qwen3VLMoeTextTopKRouter."""

    def __init__(self, hidden: int = 16, num_experts: int = 128, top_k: int = 8, norm_topk_prob: bool = True) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.2)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hidden_states, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        weights, experts = torch.topk(probs, k=self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), experts


class _DummySparseMoeModel(nn.Module):
    def __init__(self, n_layers: int = 4, num_experts: int = 128, top_k: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_DummyTopKRouter(16, num_experts, top_k, norm_topk_prob=True) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        return [layer(x) for layer in self.layers]


class _DummyLinearGateSparseMoeBlock(nn.Module):
    def __init__(self, hidden: int = 16, num_experts: int = 32, top_k: int = 4) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate(x)


def test_discover_and_persistent_gaussian_selection_only() -> None:
    torch.manual_seed(0)
    model = _DummySparseMoeModel(n_layers=3, num_experts=128, top_k=8)
    routers = discover_moe_routers(model)
    assert len(routers) == 3
    assert routers[0].num_experts == 128
    assert routers[0].top_k == 8

    x = torch.randn(1, 5, 16)
    base_out = model(x)

    # Zero perturbation must reproduce exact baseline experts and weights
    cfg_zero = RoutingPerturbationConfig(mode="none", sigma_route=0.0, agent_seed=123)
    with MoERoutingHookManager(model, cfg_zero, routers=routers) as mgr0:
        out0 = model(x)
        trace0 = mgr0.get_expert_trace()
    for (_l_b, w_b, e_b), (_l_0, w_0, e_0) in zip(base_out, out0, strict=True):
        assert torch.equal(e_b, e_0)
        assert torch.allclose(w_b, w_0, atol=1e-6)

    # Persistent Gaussian perturbation with selection_only=True changes selected experts while preserving unbiased weights
    seed_a = compute_agent_layer_seed(split="dev", scene_id="s1", arm_id="route_sigma_0.75", agent_idx=0)
    seed_b = compute_agent_layer_seed(split="dev", scene_id="s1", arm_id="route_sigma_0.75", agent_idx=1)
    cfg_a = RoutingPerturbationConfig(mode="gaussian_bias", sigma_route=0.75, selection_only=True, agent_seed=seed_a)
    cfg_b = RoutingPerturbationConfig(mode="gaussian_bias", sigma_route=0.75, selection_only=True, agent_seed=seed_b)

    with MoERoutingHookManager(model, cfg_a, routers=routers) as mgr_a:
        out_a_1 = model(x)
        out_a_2 = model(x)
        trace_a = mgr_a.get_expert_trace()
        meta_a = mgr_a.get_telemetry_metadata()

    with MoERoutingHookManager(model, cfg_b, routers=routers) as mgr_b:
        _ = model(x)
        trace_b = mgr_b.get_expert_trace()

    assert meta_a["router_api_kinds"] == ["tuple_topk_router"]
    assert meta_a["effective_selection_only"] is True
    # Persistence: identical input across repeated calls under same agent produces identical routing
    for (_, w1, e1), (_, w2, e2) in zip(out_a_1, out_a_2, strict=True):
        assert torch.equal(e1, e2)
        assert torch.allclose(w1, w2, atol=1e-6)
    # Unbiased weights check: weights match renormalized softmax of unperturbed logits gathered at selected experts
    for logits, weights, experts in out_a_1:
        expected_probs = F.softmax(logits.float(), dim=-1).gather(-1, experts.long())
        expected_probs = expected_probs / expected_probs.sum(dim=-1, keepdim=True)
        assert torch.allclose(weights.float(), expected_probs, atol=1e-5)

    # Jaccard distance: 0 with itself, strictly positive between distinct agents
    assert compute_expert_jaccard_distance(trace_a, trace_a) == 0.0
    j_ab = compute_expert_jaccard_distance(trace_a, trace_b)
    j_a0 = compute_expert_jaccard_distance(trace_a, trace0)
    assert 0.05 < j_ab <= 1.0
    assert 0.05 < j_a0 <= 1.0
    assert math.isclose(mean_pairwise_jaccard([trace_a, trace_b]), j_ab, rel_tol=1e-9)


def test_persistent_expert_dropout_excludes_masked_experts() -> None:
    torch.manual_seed(1)
    model = _DummySparseMoeModel(n_layers=2, num_experts=64, top_k=8)
    x = torch.randn(1, 4, 16)
    cfg = RoutingPerturbationConfig(mode="expert_dropout", drop_rate=0.25, agent_seed=777)
    with MoERoutingHookManager(model, cfg) as mgr:
        out = model(x)
        for layer_idx, (_, _, experts) in enumerate(out):
            masked = mgr._mask_cache[layer_idx]
            dropped_ids = set(torch.nonzero(masked, as_tuple=False).reshape(-1).tolist())
            chosen_ids = set(experts.reshape(-1).tolist())
            assert len(dropped_ids) == 16
            assert dropped_ids.isdisjoint(chosen_ids)


def test_tensor_logits_gate_fallback() -> None:
    torch.manual_seed(2)
    block = _DummyLinearGateSparseMoeBlock(hidden=16, num_experts=32, top_k=4)
    routers = discover_moe_routers(block)
    assert len(routers) == 1
    x = torch.randn(1, 3, 16)
    base = block(x)
    cfg = RoutingPerturbationConfig(mode="gaussian_bias", sigma_route=0.5, agent_seed=42)
    with MoERoutingHookManager(block, cfg, routers=routers) as mgr:
        perturbed = block(x)
        meta = mgr.get_telemetry_metadata()
    assert meta["router_api_kinds"] == ["tensor_logits_gate"]
    assert not torch.allclose(base, perturbed)


def test_pilot_go_no_go_evaluator_passes_when_all_three_gates_hold() -> None:
    records = []
    # 10 synthetic scenes across 2 domains where route_sigma_0.50 decorrelates errors and wins SLE
    for i in range(10):
        dom = "jar_3d" if i < 6 else "kubri_2d"
        truth = 100 if dom == "jar_3d" else 40
        # Systematic undercount on 1x_greedy & correlated errors on 5x_temp_0.7
        records.append(
            {
                "arm_id": "1x_greedy",
                "scene_id": f"s{i}",
                "domain": dom,
                "true_count": truth,
                "agent_idx": 0,
                "parsed_count": int(round(truth * 0.72)),
                "valid": True,
                "completion_tokens": 90,
                "expert_trace": {"0": [[0, 1, 2, 3]]},
            }
        )
        scene_shift = 0.08 if (i % 2 == 0) else -0.08
        for k in range(5):
            # Temp arm: highly correlated across agents, systematic undercount
            t_est = max(1, int(round(truth * (10 ** (-0.13 + scene_shift + 0.005 * (k - 2))))))
            records.append(
                {
                    "arm_id": "5x_temp_0.7",
                    "scene_id": f"s{i}",
                    "domain": dom,
                    "true_count": truth,
                    "agent_idx": k,
                    "parsed_count": t_est,
                    "valid": True,
                    "completion_tokens": 95,
                    "expert_trace": {"0": [[0, 1, 2, 3]]},
                }
            )
            # Route arm: anti-correlated/decorrelated errors across agents around near-unbiased mean, distinct experts
            sign = 1.0 if ((i + k) % 2 == 0) else -1.0
            r_est = max(1, int(round(truth * (10 ** (-0.04 + sign * 0.03 * (k % 3))))))
            records.append(
                {
                    "arm_id": "route_sigma_0.50",
                    "scene_id": f"s{i}",
                    "domain": dom,
                    "true_count": truth,
                    "agent_idx": k,
                    "parsed_count": r_est,
                    "valid": True,
                    "completion_tokens": 92,
                    "expert_trace": {"0": [[0, 1, 2, 3 + k]]},  # Jaccard distance = 2/5 = 0.40
                }
            )

    report = evaluate_pilot_records(records, n_boot=500)
    assert report.verdict == "GO"
    assert report.gates["gate1"]["passed"] is True
    assert report.gates["gate2"]["passed"] is True
    assert report.gates["gate3"]["passed"] is True
    md = render_pilot_markdown(report)
    assert "Verdict: **GO**" in md
    assert "route_sigma_0.50" in md


def test_run_pilot_cli_and_scene_loader(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--download-hf-dataset",
            "--output-dir",
            str(tmp_path / "out"),
            "--smoke-scenes",
            "4",
            "--scene-shard-index",
            "1",
            "--scene-shard-count",
            "2",
        ]
    )
    assert args.download_hf_dataset is True
    assert args.smoke_scenes == 4
    assert args.scene_shard_index == 1
    assert args.scene_shard_count == 2

    arms = _build_arm_specs(
        sigmas=[0.15, 0.50, 1.00],
        drop_rates=[0.10, 0.25],
        k_agents=5,
        include_full_logit_ablation=True,
    )
    arm_ids = [a["arm_id"] for a in arms]
    assert arm_ids[0] == "1x_greedy"
    assert arm_ids[1] == "5x_temp_0.7"
    assert "route_sigma_0.50_full_logit" in arm_ids
    assert "drop_p_0.25" in arm_ids

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    jsonl_rows = []
    for i in range(6):
        dom = "jar_3d" if i < 3 else "kubri_2d"
        img_file = img_dir / f"scene_{i}.png"
        img_file.write_bytes(b"fake")
        jsonl_rows.append(
            json.dumps(
                {
                    "scene_id": f"{dom}_{i}",
                    "domain": dom,
                    "answer": str(100 + i),
                    "image_path": f"/nonexistent/prefix/imgs/scene_{i}.png",
                    "fallback_count": 120.0,
                    "target_description": "beans" if dom == "jar_3d" else "blocks",
                }
            )
        )
    (tmp_path / "orchestrator_dev_val.jsonl").write_text("\n".join(jsonl_rows) + "\n", encoding="utf-8")

    scenes = load_pilot_scenes(tmp_path, "orchestrator_dev_val", smoke_scenes=4)
    assert len(scenes) == 4
    assert sum(1 for s in scenes if s["domain"] == "jar_3d") == 2
    assert sum(1 for s in scenes if s["domain"] == "kubri_2d") == 2

    _view, prompt, _max_tok = build_strategy_vlm_prompt(
        strategy="volumetric_cot", domain="jar_3d", target_description="jelly beans inside the jar"
    )
    assert "FINAL_COUNT: <positive integer>" in prompt
    parsed = parse_vlm_response(
        "Step 1...\nFINAL_COUNT: 142",
        "stop",
        strategy="volumetric_cot",
        completion_tokens=40,
        max_tokens=384,
    )
    assert parsed.valid is True
    assert parsed.guess == 142
