from __future__ import annotations

import json
from pathlib import Path

import pytest

from competition.temp_alloc.moe_routing.jev_pipeline import cmd_merge_grpo, parse_args
from competition.temp_alloc.moe_routing.jev_router import (
    bootstrap_paired_bca,
    calibrate_lambda_on_dev,
    confidence_to_k,
    eval_scene_for_seed,
    expected_scene_sle_by_k,
    parse_jev_response,
    score_jev_reward,
)


def test_confidence_to_k_mapping_bounds() -> None:
    assert confidence_to_k(1.0, k_cap=16) == 1
    assert confidence_to_k(0.99, k_cap=16) == 1
    assert confidence_to_k(0.90, k_cap=16) == 2
    assert confidence_to_k(0.50, k_cap=16) == 8
    assert confidence_to_k(0.0, k_cap=16) == 16
    assert confidence_to_k(-0.2, k_cap=16) == 16
    assert confidence_to_k(1.5, k_cap=16) == 1

    assert confidence_to_k(1.0, k_cap=5) == 1
    assert confidence_to_k(0.80, k_cap=5) == 1
    assert confidence_to_k(0.79, k_cap=5) == 2
    assert confidence_to_k(0.0, k_cap=5) == 5


def test_parse_jev_response_valid_and_invalid() -> None:
    ok = parse_jev_response('{"difficulty": "high", "confidence": 0.25, "reason": "dense jar occlusion"}')
    assert ok.valid is True
    assert ok.confidence == pytest.approx(0.25)
    assert ok.difficulty == "high"

    fenced = parse_jev_response('```json\n{"confidence": 0.72, "difficulty": "low"}\n```')
    assert fenced.valid is True
    assert fenced.confidence == pytest.approx(0.72)

    bad = parse_jev_response("I think there are 40 items")
    assert bad.valid is False
    assert bad.confidence is None

    oob = parse_jev_response('{"confidence": 1.7}')
    assert oob.valid is False


def _fake_arm_map(true_count: int = 100) -> dict[str, list[dict]]:
    # Make larger K reduce SLE cleanly by centering alternating errors around true_count
    preds = [70, 140, 80, 125, 90, 112, 95, 105, 98, 102, 97, 103, 99, 101, 100, 100]
    route_rows = [
        {
            "split": "orchestrator_dev_val",
            "arm_id": "route_sigma_0.30",
            "scene_id": "s1",
            "domain": "jar",
            "true_count": true_count,
            "fallback_count": 50.0,
            "agent_idx": i,
            "parsed_count": p,
            "valid": True,
        }
        for i, p in enumerate(preds)
    ]
    greedy_rows = [dict(route_rows[0], arm_id="1x_greedy", agent_idx=0, parsed_count=70)]
    return {"1x_greedy": greedy_rows, "route_sigma_0.30": route_rows}


def test_expected_sle_and_reward_and_seed_eval() -> None:
    arm_map = _fake_arm_map(100)
    sle_by_k = expected_scene_sle_by_k(arm_map, k_cap=16, n_bootstrap_subsets=32, seed=7)
    assert set(sle_by_k.keys()) == set(range(1, 17))
    assert sle_by_k[16] < sle_by_k[1]

    r_good, k_good = score_jev_reward(
        parsed=parse_jev_response('{"confidence": 0.25}'),
        sle_by_k=sle_by_k,
        k_cap=16,
        lambda_compute=0.002,
    )
    assert k_good == 12
    assert r_good == pytest.approx(-(sle_by_k[12] + 0.002 * (11 / 15)))

    r_bad, k_bad = score_jev_reward(
        parsed=parse_jev_response("broken"),
        sle_by_k=sle_by_k,
        k_cap=16,
        lambda_compute=0.002,
    )
    assert k_bad == 1
    assert r_bad < -0.5

    pred0, sle0, mae0 = eval_scene_for_seed(arm_map, k=4, eval_seed=0)
    pred1, sle1, mae1 = eval_scene_for_seed(arm_map, k=4, eval_seed=1)
    assert pred0 > 0 and pred1 > 0
    assert sle0 >= 0.0 and sle1 >= 0.0
    assert mae0 >= 0.0 and mae1 >= 0.0


def test_calibrate_lambda_and_bca_and_merge_grpo(tmp_path: Path) -> None:
    bank = {
        ("orchestrator_dev_val", "s1"): _fake_arm_map(100),
        ("orchestrator_dev_val", "s2"): _fake_arm_map(80),
    }
    cal = calibrate_lambda_on_dev(bank, split="orchestrator_dev_val", k_cap=16)
    assert "grid" in cal and len(cal["grid"]) >= 5
    assert cal["grid"][0]["lambda_compute"] > 0.0

    lo, hi = bootstrap_paired_bca([-0.02, -0.01, -0.03, -0.015, -0.025], n_resamples=500, seed=0)
    assert lo < -0.018 < hi < 0.0

    r1 = tmp_path / "r1.jsonl"
    r2 = tmp_path / "r2.jsonl"
    out = tmp_path / "merged.jsonl"
    prompt = [{"role": "user", "content": [{"type": "text", "text": "scene 1"}]}]
    r1.write_text(json.dumps({"prompt": prompt, "completions": [[{"role": "assistant", "content": "a"}]], "rewards": [-0.1]}) + "\n")
    r2.write_text(json.dumps({"prompt": prompt, "completions": [[{"role": "assistant", "content": "b"}]], "rewards": [-0.05]}) + "\n")
    args = parse_args(["merge-grpo", "--inputs", str(r1), str(r2), "--output-jsonl", str(out)])
    cmd_merge_grpo(args)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 1
    assert len(rows[0]["completions"]) == 2
    assert rows[0]["rewards"] == [-0.1, -0.05]
