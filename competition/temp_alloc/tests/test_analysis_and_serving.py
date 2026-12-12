"""Behavioral unit and integration tests for temp_alloc serving and analysis."""

import asyncio
import hashlib
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image
from scipy import stats

from competition.temp_alloc.analysis import (
    PilotDataset,
    apply_bias_correction,
    bca_paired_bootstrap,
    build_candidate_pool,
    build_markdown_report,
    check_equivalence,
    classify_occlusion_regime,
    compute_confirmatory_sample_size,
    compute_exact_pilot_replay,
    enumerate_multisets,
    evaluate_dev_val_candidates,
    fit_part2_hurdle,
    fit_quadratic_surrogate,
    holm_bonferroni,
    mae_beans,
    minimize_surrogate_5d,
    multiset_to_temperatures,
    propose_1d_candidates,
    random_mix_multiset_weight,
    rmse_log10,
    squared_log_error,
    to_json_compatible,
    write_report_bundle,
)
from competition.temp_alloc.serving import (
    DEFAULT_PILOT_GRID,
    DEFAULT_PROMPT,
    AsyncInferenceClient,
    DrawSpec,
    GpuInfo,
    aggregate_swarm,
    build_chat_completion_payload,
    build_vllm_serve_command,
    compute_fallback_count,
    deterministic_seed,
    evaluate_preflight,
    execute_stage,
    load_lossless_png,
    parse_positive_int,
    resolve_tensor_parallel_size,
    run_preflight_with_fallback,
    shuffle_draw_specs,
)
from competition.temp_alloc.serving.client import hash_prompt
from competition.temp_alloc.serving.vllm_runner import STAGE_DEFAULT_SPLIT, parse_args, run_cli


def _create_dummy_png(
    path: Path, size: tuple[int, int] = (768, 768), color: tuple[int, int, int] = (12, 34, 56)
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def _make_completion_response(text: str, finish_reason: str = "stop") -> httpx.Response:
    body = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 600, "completion_tokens": 3},
    }
    return httpx.Response(200, json=body)


def test_parser_strict_rules() -> None:
    """Verify strict ASCII positive-integer parsing and failure_reason labels."""
    ok = parse_positive_int("  142 \n", "stop")
    assert ok.valid is True
    assert ok.parsed_count == 142
    assert ok.failure_reason == "none"

    ok_none_finish = parse_positive_int("77", None)
    assert ok_none_finish.valid is True
    assert ok_none_finish.parsed_count == 77

    trunc = parse_positive_int("42", "length")
    assert trunc.valid is False
    assert trunc.parsed_count is None
    assert trunc.failure_reason == "truncated"

    for empty_text in ("", "   \n\t ", None):
        res = parse_positive_int(empty_text, "stop")
        assert res.valid is False
        assert res.parsed_count is None
        assert res.failure_reason == "empty"

    for bad_text in ("²", "١٢", "０", "①", "42 beans", "1,000", "-5", "+12", "12.0", "12\n34"):
        res = parse_positive_int(bad_text, "stop")
        assert res.valid is False, f"Expected rejection for {bad_text!r}"
        assert res.parsed_count is None
        assert res.failure_reason == "non_digit"

    for zero_text in ("0", "000"):
        res = parse_positive_int(zero_text, "stop")
        assert res.valid is False
        assert res.parsed_count is None
        assert res.failure_reason == "zero_or_negative"


def test_aggregate_swarm_geometric_median_and_fallback() -> None:
    """Verify k in {3,4,5} log10-median math and k < 3 fallback behavior."""
    fallback = compute_fallback_count([20, 80, 100, 400])
    assert math.isclose(fallback, math.sqrt(80 * 100), rel_tol=1e-9)

    agg5 = aggregate_swarm([10, 200, 30, 80, 50], fallback)
    assert agg5.used_fallback is False
    assert agg5.valid_count == 5
    assert math.isclose(agg5.estimate, 50.0, rel_tol=1e-9)

    agg3 = aggregate_swarm([10, 100, 40], fallback)
    assert agg3.used_fallback is False
    assert agg3.valid_count == 3
    assert math.isclose(agg3.estimate, 40.0, rel_tol=1e-9)

    # Geometric mean of middle two (20 and 80) is 40.0, distinct from arithmetic 50.0.
    agg4 = aggregate_swarm([10, 20, 80, 200], fallback)
    assert agg4.used_fallback is False
    assert agg4.valid_count == 4
    assert math.isclose(agg4.estimate, 40.0, rel_tol=1e-9)

    for few in ([20, 80], [20], []):
        agg_fb = aggregate_swarm(few, fallback)
        assert agg_fb.used_fallback is True
        assert agg_fb.valid_count == len(few)
        assert math.isclose(agg_fb.estimate, fallback, rel_tol=1e-12)


def test_client_seed_payload_and_lossless_png(tmp_path: Path) -> None:
    """Verify deterministic 31-bit seed, lossless PNG bytes, and frozen decoding payload."""
    png_path = _create_dummy_png(tmp_path / "jar.png")
    raw_bytes = png_path.read_bytes()
    img_payload = load_lossless_png(png_path)
    assert img_payload.width == 768
    assert img_payload.height == 768
    assert img_payload.sha256 == hashlib.sha256(raw_bytes).hexdigest()
    assert img_payload.data_url.startswith("data:image/png;base64,")

    seed_a = deterministic_seed("dev_pilot", "scene_01", "pilot", 0.0, 0)
    seed_b = deterministic_seed("dev_pilot", "scene_01", "pilot", 0, 0)
    seed_c = deterministic_seed("dev_pilot", "scene_01", "pilot", 0.3, 0)
    assert seed_a == seed_b
    assert seed_a != seed_c
    assert 0 <= seed_a < (2**31 - 1)

    payload_qwen = build_chat_completion_payload(
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
        image_data_url=img_payload.data_url,
        temperature=0.7,
        seed=seed_c,
        disable_thinking=False,
    )
    assert len(payload_qwen["messages"]) == 1
    assert payload_qwen["messages"][0]["role"] == "user"
    assert payload_qwen["messages"][0]["content"][1]["text"] == DEFAULT_PROMPT
    assert payload_qwen["n"] == 1
    assert payload_qwen["temperature"] == 0.7
    assert payload_qwen["top_p"] == 1.0
    assert payload_qwen["presence_penalty"] == 0.0
    assert payload_qwen["frequency_penalty"] == 0.0
    assert payload_qwen["max_tokens"] == 24
    assert payload_qwen["top_k"] == -1
    assert payload_qwen["min_p"] == 0.0
    assert payload_qwen["repetition_penalty"] == 1.0
    assert "chat_template_kwargs" not in payload_qwen
    assert "response_format" not in payload_qwen

    payload_gemma = build_chat_completion_payload(
        model="google/gemma-4-26B-A4B-it",
        image_data_url=img_payload.data_url,
        temperature=0.7,
        seed=seed_c,
        disable_thinking=True,
    )
    assert payload_gemma["chat_template_kwargs"] == {"enable_thinking": False}


def test_async_client_mock_http_and_resume(tmp_path: Path) -> None:
    """Verify async n=1 execution, full JSONL logging, shuffled order, and safe resume."""
    img1 = _create_dummy_png(tmp_path / "s1.png", color=(10, 20, 30))
    img2 = _create_dummy_png(tmp_path / "s2.png", color=(40, 50, 60))

    observed_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        observed_requests.append(body)
        return _make_completion_response(str(85 + int(round(body["temperature"] * 10))))

    transport = httpx.MockTransport(handler)
    client = AsyncInferenceClient(
        base_url="http://mock-vllm.local",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        checkpoint_revision="rev123",
        container_digest="sha256:abc",
        transport=transport,
        max_concurrency=4,
    )
    specs_part1 = [
        DrawSpec("dev_pilot", "pilot", "s1", str(img1), 0.0, 0),
        DrawSpec("dev_pilot", "pilot", "s1", str(img1), 0.7, 0),
        DrawSpec("dev_pilot", "pilot", "s2", str(img2), 0.3, 0),
    ]
    shuffled = shuffle_draw_specs(specs_part1, shuffle_seed=42)
    assert len(shuffled) == 3

    out_jsonl = tmp_path / "pilot_draws.jsonl"
    res1 = asyncio.run(client.run_draws(specs_part1, output_jsonl=out_jsonl, shuffle_seed=42))
    assert len(res1) == 3
    assert len(observed_requests) == 3

    expected_keys = {
        "scene_id",
        "split",
        "arm_id",
        "T",
        "draw_idx",
        "prompt_hash",
        "image_sha256",
        "image_width",
        "image_height",
        "model_id",
        "checkpoint_revision",
        "container_digest",
        "decoding_settings",
        "seed",
        "raw_text",
        "finish_reason",
        "parsed_count",
        "valid",
        "failure_reason",
        "prompt_tokens",
        "completion_tokens",
        "latency_ms",
    }
    assert expected_keys.issubset(res1[0].keys())
    assert res1[0]["valid"] is True
    assert res1[0]["failure_reason"] == "none"

    specs_part2 = [
        *specs_part1,
        DrawSpec("dev_pilot", "pilot", "s2", str(img2), 1.0, 0),
        DrawSpec("dev_pilot", "pilot", "s2", str(img2), 1.3, 0),
    ]
    observed_requests.clear()
    res2 = asyncio.run(client.run_draws(specs_part2, output_jsonl=out_jsonl, shuffle_seed=42, resume=True))
    assert len(res2) == 5
    # Only the 2 missing draws should have been sent over HTTP.
    assert len(observed_requests) == 2
    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5


def test_draw_spec_prompt_override_and_stage_default_split(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify per-scene DrawSpec.prompt overrides and STAGE_DEFAULT_SPLIT filtering in run_cli."""
    img = _create_dummy_png(tmp_path / "obj.png", color=(90, 80, 70))
    custom_prompt = "Estimate visible skateboards. Return one positive integer and nothing else."
    captured_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        text_parts = [p["text"] for p in body["messages"][0]["content"] if p["type"] == "text"]
        captured_prompts.append(text_parts[0])
        return _make_completion_response("17")

    client = AsyncInferenceClient(
        base_url="http://mock-vllm.local",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        transport=httpx.MockTransport(handler),
    )
    recs = asyncio.run(
        client.run_draws(
            [
                DrawSpec("kubricount_transfer", "1_greedy", "k0", str(img), 0.0, 0, prompt=custom_prompt),
                DrawSpec("confirmatory", "1_greedy", "c0", str(img), 0.0, 0),
            ],
            output_jsonl=tmp_path / "prompt_draws.jsonl",
            resume=False,
        )
    )
    by_sid = {rec["scene_id"]: rec for rec in recs}
    assert captured_prompts[0] != captured_prompts[1]
    assert set(captured_prompts) == {custom_prompt, DEFAULT_PROMPT}
    assert by_sid["k0"]["prompt_hash"] == hash_prompt(custom_prompt)
    assert by_sid["c0"]["prompt_hash"] == hash_prompt(DEFAULT_PROMPT)

    # Multi-split manifest must filter down to STAGE_DEFAULT_SPLIT when --split is omitted.
    assert STAGE_DEFAULT_SPLIT["kubricount_transfer"] == "kubricount_transfer"
    manifest_path = tmp_path / "multi_split_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(
            [
                json.dumps({"scene_id": "pre_0", "split": "preflight", "image_path": str(img), "true_count": 50}),
                json.dumps(
                    {
                        "scene_id": "kubri_0",
                        "split": "kubricount_transfer",
                        "image_path": str(img),
                        "true_count": 17,
                        "prompt": custom_prompt,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    recorded_scenes: list[str] = []

    async def fake_wait_for_vllm_health(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    async def fake_fetch_server_metadata(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"model_id": "mock"}

    async def fake_execute_stage(**kwargs: Any) -> dict[str, Any]:
        recorded_scenes.extend(str(s["scene_id"]) for s in kwargs["scenes"])
        return {
            "stage": kwargs["stage"],
            "summary": {"valid_calls": len(kwargs["scenes"]), "total_calls": len(kwargs["scenes"])},
        }

    from competition.temp_alloc.serving import vllm_runner as vr  # noqa: PLC0415

    monkeypatch.setattr(vr, "wait_for_vllm_health", fake_wait_for_vllm_health)
    monkeypatch.setattr(vr, "fetch_server_metadata", fake_fetch_server_metadata)
    monkeypatch.setattr(vr, "execute_stage", fake_execute_stage)

    cli_args = parse_args(
        [
            "--stage",
            "kubricount_transfer",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--base-url",
            "http://127.0.0.1:9999",
        ]
    )
    asyncio.run(run_cli(cli_args))
    assert recorded_scenes == ["kubri_0"]


def test_preflight_evaluator_and_cap_fallback_ladder(tmp_path: Path) -> None:
    """Verify >=38/40 valid, <=1/40 truncated, diversity checks, and 1.3->1.2->1.0 fallback."""
    scenes = [
        {"scene_id": f"pre_{idx:02d}", "image_path": str(_create_dummy_png(tmp_path / f"pre_{idx:02d}.png"))}
        for idx in range(10)
    ]

    # Scenario 1: 1.3 fails truncation at T=1.3, 1.2 fails non-digit at T=1.2, 1.0 passes.
    call_counter: dict[float, int] = defaultdict(int)

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        temp = round(float(body["temperature"]), 2)
        idx = call_counter[temp]
        call_counter[temp] += 1
        if temp == 1.3 and idx < 2:
            return _make_completion_response("42", finish_reason="length")
        if temp == 1.2 and idx < 3:
            return _make_completion_response("about 42 beans", finish_reason="stop")
        return _make_completion_response(str(40 + (idx % 5)), finish_reason="stop")

    client = AsyncInferenceClient(
        base_url="http://mock-vllm.local",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        transport=httpx.MockTransport(fallback_handler),
        max_concurrency=4,
    )
    res_ok = asyncio.run(run_preflight_with_fallback(client, scenes, output_jsonl=tmp_path / "pre_ok.jsonl"))
    assert res_ok.passed is True
    assert res_ok.selected_t_cap == 1.0
    assert res_ok.selected_grid == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert [ev.t_cap for ev in res_ok.evaluations] == [1.3, 1.2, 1.0]

    # Scenario 2: Degenerate identical output at T=0.7 must fail preflight even if valid.
    records_degen = []
    for temp in DEFAULT_PILOT_GRID:
        for s_idx in range(10):
            for _d_idx in range(4):
                records_degen.append(
                    {
                        "scene_id": f"s_{s_idx}",
                        "T": temp,
                        "valid": True,
                        "parsed_count": 50,
                        "raw_text": "50",
                        "finish_reason": "stop",
                        "failure_reason": "none",
                    }
                )
    ev_degen = evaluate_preflight(records_degen, expected_grid=DEFAULT_PILOT_GRID)
    assert ev_degen.passed is False
    assert set(ev_degen.failed_temperatures) == {0.7, 1.0, 1.3}

    # Scenario 3: T=0.0 failure halts immediately rather than wasting cap fallbacks.
    def t0_fail_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        temp = round(float(body["temperature"]), 2)
        if temp == 0.0:
            return _make_completion_response("", finish_reason="stop")
        return _make_completion_response("42", finish_reason="stop")

    client_halt = AsyncInferenceClient(
        base_url="http://mock-vllm.local",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        transport=httpx.MockTransport(t0_fail_handler),
        max_concurrency=4,
    )
    res_halt = asyncio.run(run_preflight_with_fallback(client_halt, scenes, output_jsonl=tmp_path / "pre_halt.jsonl"))
    assert res_halt.passed is False
    assert res_halt.selected_t_cap is None
    assert len(res_halt.evaluations) == 1


def test_vllm_runner_tp_command_and_stage_execution(tmp_path: Path) -> None:
    """Verify TP selection, Qwen3-VL vs Gemma 4 CLI flags, and blind stage execution."""
    h100_pair = [GpuInfo(0, "NVIDIA H100 80GB HBM3", 81559), GpuInfo(1, "NVIDIA H100 80GB HBM3", 81559)]
    h200_single = [GpuInfo(0, "NVIDIA H200", 143771)]
    rtx6000 = [GpuInfo(0, "NVIDIA RTX PRO 6000 Blackwell", 97887)]

    assert resolve_tensor_parallel_size("Qwen/Qwen3-VL-30B-A3B-Instruct", h100_pair) == 2
    assert resolve_tensor_parallel_size("Qwen/Qwen3-VL-30B-A3B-Instruct", h200_single) == 1
    assert resolve_tensor_parallel_size("Qwen/Qwen3-VL-30B-A3B-Instruct", rtx6000) == 1

    qwen_cmd = build_vllm_serve_command("Qwen/Qwen3-VL-30B-A3B-Instruct", tensor_parallel_size=2)
    assert "--dtype" in qwen_cmd and "bfloat16" in qwen_cmd
    assert "--generation-config" in qwen_cmd and "vllm" in qwen_cmd
    assert "--enable-prefix-caching" in qwen_cmd
    assert "--mm-processor-kwargs" in qwen_cmd
    assert '{"min_pixels": 589824, "max_pixels": 589824}' in qwen_cmd

    gemma_cmd = build_vllm_serve_command("google/gemma-4-26B-A4B-it", tensor_parallel_size=1)
    assert "--mm-processor-kwargs" not in gemma_cmd

    scenes = [
        {
            "scene_id": f"c_{idx}",
            "split": "confirmatory",
            "image_path": str(_create_dummy_png(tmp_path / f"c_{idx}.png")),
            "true_count": 50 + idx * 25,
        }
        for idx in range(3)
    ]
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(json.dumps(body["messages"]))
        return _make_completion_response("90")

    client = AsyncInferenceClient(
        base_url="http://mock-vllm.local",
        model_id="google/gemma-4-26B-A4B-it",
        disable_thinking=True,
        transport=httpx.MockTransport(handler),
    )
    manifest = asyncio.run(
        execute_stage(
            stage="gemma4_transfer",
            client=client,
            scenes=scenes,
            output_dir=tmp_path / "stage_out",
            arms_config={"tuned_1d": [0.3] * 5},
            include_random_mix=True,
            include_oracle_closest=True,
        )
    )
    assert manifest["summary"]["total_calls"] == 3 * (5 + 5 + 10)
    assert manifest["summary"]["valid_calls"] == manifest["summary"]["total_calls"]
    for msg in seen_prompts:
        assert "true_count" not in msg


def test_metrics_bca_wilcoxon_holm_and_power() -> None:
    """Verify SLE, RMSE, BCa vs scipy.stats.bootstrap, equivalence, Holm, and power formula."""
    assert math.isclose(squared_log_error(200.0, 100.0), math.log10(2.0) ** 2, rel_tol=1e-12)
    assert math.isclose(rmse_log10([100.0, 200.0], [100.0, 100.0]), math.sqrt(0.5) * math.log10(2.0), rel_tol=1e-12)
    assert math.isclose(mae_beans([90.0, 115.0], [100.0, 100.0]), 12.5, rel_tol=1e-12)

    rng = np.random.default_rng(7)
    base_losses = rng.gamma(shape=2.0, scale=0.02, size=80)
    new_losses = np.maximum(0.001, base_losses - 0.012 + rng.normal(0.0, 0.006, size=80))
    res = bca_paired_bootstrap(new_losses, base_losses, n_boot=5000, seed=123, equivalence_margin=0.05)

    scipy_res = stats.bootstrap(
        (new_losses - base_losses,),
        np.mean,
        n_resamples=5000,
        method="BCa",
        random_state=123,
    )
    assert abs(res.ci_low - float(scipy_res.confidence_interval.low)) < 0.003
    assert abs(res.ci_high - float(scipy_res.confidence_interval.high)) < 0.003
    assert res.verdict == "superior"
    assert res.wilcoxon_p < 0.01

    assert check_equivalence(-0.01, 0.01, 0.02) is True
    assert check_equivalence(-0.025, 0.01, 0.02) is False

    zero_res = bca_paired_bootstrap(base_losses, base_losses, n_boot=500, equivalence_margin=0.01)
    assert zero_res.mean_diff == 0.0
    assert zero_res.verdict == "equivalent"
    assert zero_res.wilcoxon_p == 1.0

    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert [round(val, 4) for val in adj] == [0.03, 0.06, 0.06, 0.02]

    # Sample size formula: ceil(10.51 * (s_d / delta_min)**2) clamped to [60, 150].
    diffs = np.array([0.0, 0.02, -0.02, 0.04, -0.04])
    s_d = float(np.std(diffs, ddof=1))
    ss_mid = compute_confirmatory_sample_size(diffs, delta_min=0.01)
    assert ss_mid.raw_n == math.ceil(10.51 * (s_d / 0.01) ** 2)
    assert ss_mid.n_conf == ss_mid.raw_n
    assert compute_confirmatory_sample_size(diffs, delta_min=1.0).n_conf == 60
    assert compute_confirmatory_sample_size(diffs, delta_min=1e-4).n_conf == 150


def _bruteforce_multiset_expectation(
    draws: np.ndarray,
    truths: np.ndarray,
    multiset: Sequence[int],
    fallback: float,
) -> tuple[float, float, float | None]:
    """Direct itertools.combinations brute-force oracle for exact multiset verification."""
    scene_losses: list[float] = []
    scene_fbs: list[float] = []
    scene_cc: list[float] = []
    draws_per_t = draws.shape[2]

    for s_idx in range(draws.shape[0]):
        per_t_combos = [list(itertools.combinations(range(draws_per_t), count)) for count in multiset]
        losses: list[float] = []
        fbs: list[float] = []
        cc_losses: list[float] = []
        for choice_tuple in itertools.product(*per_t_combos):
            valid_vals: list[int] = []
            for g_idx, idx_group in enumerate(choice_tuple):
                for d_idx in idx_group:
                    val = draws[s_idx, g_idx, d_idx]
                    if not np.isnan(val):
                        valid_vals.append(int(round(val)))
            agg = aggregate_swarm(valid_vals, fallback)
            sle = squared_log_error(agg.estimate, float(truths[s_idx]))
            losses.append(sle)
            fbs.append(1.0 if agg.used_fallback else 0.0)
            if not agg.used_fallback:
                cc_losses.append(sle)
        scene_losses.append(float(np.mean(losses)))
        scene_fbs.append(float(np.mean(fbs)))
        if cc_losses:
            scene_cc.append(float(np.mean(cc_losses)))
    cc_mean = float(np.mean(scene_cc)) if scene_cc else None
    return float(np.mean(scene_losses)), float(np.mean(scene_fbs)), cc_mean


def test_exact_pilot_replay_matches_bruteforce() -> None:
    """Verify all 126 multisets, k=4/fallback handling, random_mix, oracle, and CV against brute force."""
    rng = np.random.default_rng(11)
    grid = (0.0, 0.3, 0.7, 1.0, 1.3)
    n_scenes, n_grid, draws_per_t = 6, 5, 8
    truths = np.array([30.0, 55.0, 90.0, 130.0, 210.0, 340.0])
    draws = np.empty((n_scenes, n_grid, draws_per_t), dtype=np.float64)
    for s_idx in range(n_scenes):
        for g_idx in range(n_grid):
            vals = truths[s_idx] * (10.0 ** rng.normal(0.02 * (g_idx - 2), 0.08, size=draws_per_t))
            draws[s_idx, g_idx] = np.maximum(1.0, np.round(vals))
    # Inject invalid draws to exercise both k=4 geometric medians and k<3 fallback.
    draws[0, 4, :6] = np.nan
    draws[1, 3, :4] = np.nan
    draws[2, 2, 0] = np.nan

    fallback = compute_fallback_count(truths)
    dataset = PilotDataset(
        scene_ids=tuple(f"s_{i}" for i in range(n_scenes)),
        truths=truths,
        grid=grid,
        draws=draws,
        fallback_count=fallback,
    )
    summary = compute_exact_pilot_replay(dataset, n_folds=3, cv_seed=5)
    assert len(summary.allocations) == 126

    # Check exact analytical match against itertools.combinations brute force across representative multisets.
    probe_multisets = [
        (5, 0, 0, 0, 0),
        (0, 0, 0, 0, 5),
        (2, 2, 1, 0, 0),
        (1, 1, 1, 1, 1),
        (0, 1, 2, 1, 1),
        (0, 0, 2, 2, 1),
    ]
    by_multiset = {alloc.multiset: alloc for alloc in summary.allocations}
    for ms in probe_multisets:
        bf_sle, bf_fb, bf_cc = _bruteforce_multiset_expectation(draws, truths, ms, fallback)
        got = by_multiset[ms]
        assert math.isclose(got.mean_sle, bf_sle, rel_tol=1e-11, abs_tol=1e-12)
        assert math.isclose(got.fallback_rate, bf_fb, rel_tol=1e-11, abs_tol=1e-12)
        if bf_cc is not None and got.complete_case_sle is not None:
            assert math.isclose(got.complete_case_sle, bf_cc, rel_tol=1e-11, abs_tol=1e-12)

    # Verify random_mix weights sum to 1.0 over 3,120 non-monotone tuples.
    weights = [random_mix_multiset_weight(m, n_grid=5) for m in enumerate_multisets(5, 5)]
    assert math.isclose(sum(weights), 1.0, rel_tol=1e-12)
    expected_rm_sle = sum(w * by_multiset[m].mean_sle for w, m in zip(weights, enumerate_multisets(5, 5), strict=True))
    assert math.isclose(summary.baselines["random_mix"].mean_sle, expected_rm_sle, rel_tol=1e-12)

    assert set(summary.baselines.keys()) == {
        "1_greedy",
        "5_greedy",
        "random_mix",
        "oracle_closest_guess",
        "dev_selected",
    }
    assert summary.baselines["1_greedy"].calls_per_scene == 1
    assert summary.baselines["oracle_closest_guess"].calls_per_scene == 10
    assert math.isclose(sum(summary.oracle_selection_probs.values()), 1.0, rel_tol=1e-12)
    assert len(summary.cv_folds) == 3
    assert summary.best_multiset.mean_sle <= summary.best_shared.mean_sle + 1e-12


def test_part2_hurdle_recovers_mechanism_and_handles_all_valid() -> None:
    """Verify Part 2 hurdle diagnostics, CV, simulation, nomination, and 100%-valid handling."""
    rng = np.random.default_rng(2026)
    grid = (0.0, 0.3, 0.7, 1.0, 1.3)
    n_scenes = 30
    scene_meta: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    all_valid_records: list[dict[str, Any]] = []

    for s_idx in range(n_scenes):
        sid = f"pilot_{s_idx:02d}"
        vis = 0.80 if s_idx < 10 else 0.55 if s_idx < 20 else 0.30
        truth = float(np.round(30.0 * (1.08**s_idx)))
        scene_meta[sid] = {
            "true_count": truth,
            "visible_fraction": vis,
            "occlusion_regime": classify_occlusion_regime(vis),
        }
        scene_shift = rng.normal(0.0, 0.03)
        for temp in grid:
            # Opposite signed biases at T=0 (-0.08) vs T=1.3 (+0.09), amplified by occlusion.
            occ_mult = 1.4 if vis < 0.45 else 1.0
            bias_t = (-0.08 + 0.13 * temp) * occ_mult
            p_valid = 1.0 if temp < 1.0 else 0.80 if temp == 1.0 else 0.65
            for d_idx in range(8):
                err = scene_shift + bias_t + rng.normal(0.0, 0.02 + 0.015 * temp)
                guess = max(1, int(round(truth * (10.0**err))))
                is_valid = bool(rng.random() < p_valid)
                records.append(
                    {
                        "scene_id": sid,
                        "T": temp,
                        "draw_idx": d_idx,
                        "valid": is_valid,
                        "parsed_count": guess if is_valid else None,
                    }
                )
                all_valid_records.append(
                    {
                        "scene_id": sid,
                        "T": temp,
                        "draw_idx": d_idx,
                        "valid": True,
                        "parsed_count": guess,
                    }
                )

    summary = fit_part2_hurdle(records, scene_meta, grid=grid, n_sim=400, min_predicted_advantage=1e-4, seed=0)
    assert summary.validity_model.is_degenerate is False
    assert summary.validity_model.temperature_coefs[1.3] < -0.5
    assert summary.fe_omnibus_p < 1e-4
    assert summary.max_opposite_sign_scene_rate > 0.3
    assert summary.occlusion_interaction_p is not None and summary.occlusion_interaction_p < 0.05
    assert summary.cv_rmse_with_temp < summary.cv_rmse_scene_only
    assert summary.predicted_advantage > 1e-4
    assert summary.nominated_mix is not None
    assert summary.null_mechanism is False

    # Degenerate 100%-valid case must succeed cleanly without sklearn LogisticRegression error.
    all_valid_summary = fit_part2_hurdle(all_valid_records, scene_meta, grid=grid, n_sim=200, seed=0)
    assert all_valid_summary.validity_model.is_degenerate is True
    assert math.isclose(all_valid_summary.validity_model.constant_prob, 1.0, rel_tol=1e-12)


def test_part3_surrogate_recovery_candidates_and_freeze() -> None:
    """Verify Ridge LOO-CV surrogate recovery, equal B_eval=20 pools, and dev_val freeze."""
    grid = (0.0, 0.3, 0.7, 1.0, 1.3)
    t_cap = 1.3
    multisets = enumerate_multisets(5, 5)
    allocs = np.asarray([multiset_to_temperatures(ms, grid) for ms in multisets], dtype=np.float64)

    t_true = np.array([0.10, 0.25, 0.55, 0.90, 1.15])
    weights = np.array([0.05, 0.07, 0.09, 0.07, 0.06])
    losses = 0.01 + np.sum(weights * ((allocs - t_true[None, :]) ** 2), axis=1)

    surrogate = fit_quadratic_surrogate(allocs, losses)
    assert surrogate.in_sample_r2 > 0.999
    assert surrogate.loo_rmse < 1e-3

    optima = minimize_surrogate_5d(surrogate, t_cap, seed=0)
    best_opt, _ = optima[0]
    assert np.max(np.abs(np.asarray(best_opt) - t_true)) < 0.05

    pool = build_candidate_pool(t_cap, allocs, losses, surrogate, b_eval=20, seed=0)
    assert len(pool.candidates_1d) == 20
    assert len(pool.candidates_5d) == 20
    assert len(set(pool.candidates_1d)) == 20
    assert len(set(pool.candidates_5d)) == 20
    for cand in pool.candidates_5d:
        assert list(cand) == sorted(cand)
        assert cand[0] >= 0.0 and cand[-1] <= t_cap

    # Evaluate on synthetic dev_val draws with systematic +0.10 log10 upward bias on 1D.
    scene_truths = {f"val_{i:02d}": 50.0 + 10.0 * i for i in range(12)}
    arm_vectors: dict[str, tuple[float, ...]] = {}
    arm_families: dict[str, str] = {}
    draw_records: list[dict[str, Any]] = []
    for idx, cand in enumerate(pool.candidates_1d):
        arm_id = f"1d_{idx:02d}"
        arm_vectors[arm_id] = cand
        arm_families[arm_id] = "1d"
        for sid, truth in scene_truths.items():
            # Make candidate idx=5 closest to unbiased truth +0.10 shift.
            shift = 0.10 + 0.05 * abs(cand[0] - 0.35)
            guess = int(round(truth * (10.0**shift)))
            for d_idx in range(5):
                draw_records.append(
                    {
                        "arm_id": arm_id,
                        "scene_id": sid,
                        "T": cand[0],
                        "draw_idx": d_idx,
                        "valid": True,
                        "parsed_count": guess,
                    }
                )
    for idx, cand in enumerate(pool.candidates_5d):
        arm_id = f"5d_{idx:02d}"
        arm_vectors[arm_id] = cand
        arm_families[arm_id] = "5d"
        dist = float(np.linalg.norm(np.asarray(cand) - t_true))
        for sid, truth in scene_truths.items():
            shift = 0.02 + 0.05 * dist
            guess = int(round(truth * (10.0**shift)))
            for d_idx in range(5):
                draw_records.append(
                    {
                        "arm_id": arm_id,
                        "scene_id": sid,
                        "T": cand[d_idx],
                        "draw_idx": d_idx,
                        "valid": True,
                        "parsed_count": guess,
                    }
                )

    freeze = evaluate_dev_val_candidates(
        draw_records,
        scene_truths,
        arm_vectors=arm_vectors,
        arm_families=arm_families,
        fallback_count=100.0,
    )
    assert math.isclose(freeze.b_hat, 0.10, abs_tol=0.03)
    assert freeze.bias_corrected_1d_mean_sle < freeze.best_1d.mean_sle
    assert math.isclose(apply_bias_correction(100.0 * (10.0**0.1), 0.1), 100.0, rel_tol=1e-9)


def test_report_bundle_generation(tmp_path: Path) -> None:
    """Verify JSON, Markdown tables, and all 5 publication PNG figures render cleanly."""
    rng = np.random.default_rng(99)
    grid = (0.0, 0.3, 0.7, 1.0, 1.3)
    truths = np.array([30.0, 60.0, 120.0, 200.0, 320.0])
    draws = np.empty((5, 5, 8), dtype=np.float64)
    scene_meta: dict[str, dict[str, Any]] = {}
    part2_records: list[dict[str, Any]] = []
    for s_idx in range(5):
        sid = f"rep_{s_idx}"
        vis = [0.85, 0.75, 0.55, 0.35, 0.25][s_idx]
        scene_meta[sid] = {
            "true_count": float(truths[s_idx]),
            "visible_fraction": vis,
            "occlusion_regime": classify_occlusion_regime(vis),
        }
        for g_idx, temp in enumerate(grid):
            vals = np.round(truths[s_idx] * (10.0 ** rng.normal(0.02 * (g_idx - 1), 0.05, size=8)))
            draws[s_idx, g_idx] = np.maximum(1.0, vals)
            for d_idx in range(8):
                part2_records.append(
                    {
                        "scene_id": sid,
                        "T": temp,
                        "draw_idx": d_idx,
                        "valid": True,
                        "parsed_count": int(draws[s_idx, g_idx, d_idx]),
                    }
                )

    pilot_summary = compute_exact_pilot_replay(
        PilotDataset(
            scene_ids=tuple(sorted(scene_meta.keys())),
            truths=truths,
            grid=grid,
            draws=draws,
            fallback_count=compute_fallback_count(truths),
        ),
        n_folds=5,
    )
    part2_summary = fit_part2_hurdle(part2_records, scene_meta, grid=grid, n_folds=5, n_sim=100, seed=0)

    bundle = {
        "pilot": pilot_summary,
        "part2": part2_summary,
        "equivalence_margin": 0.005,
        "confirmatory_contrasts": [
            {
                "name": "5D vs 1D (Primary)",
                "n_scenes": 100,
                "mean_diff": -0.0021,
                "ci_low": -0.0038,
                "ci_high": -0.0004,
                "wilcoxon_p": 0.014,
                "holm_p": None,
                "verdict": "superior",
            },
            {
                "name": "5D vs Bias-Corrected 1D",
                "n_scenes": 100,
                "mean_diff": 0.0005,
                "ci_low": -0.0012,
                "ci_high": 0.0022,
                "wilcoxon_p": 0.54,
                "holm_p": 0.54,
                "verdict": "equivalent",
            },
        ],
        "transfer": {
            "ood_transfer": [
                {"arm": "1_greedy", "mean_sle": 0.022, "rmse_log10": 0.148, "mean_mae_beans": 21.0, "valid_rate": 1.0},
                {
                    "arm": "tuned_1d",
                    "mean_sle": 0.017,
                    "rmse_log10": 0.130,
                    "mean_mae_beans": 18.2,
                    "valid_rate": 0.99,
                },
                {"arm": "opt_5d", "mean_sle": 0.015, "rmse_log10": 0.122, "mean_mae_beans": 17.1, "valid_rate": 0.99},
            ],
            "kubricount": [
                {
                    "arm": "1_greedy",
                    "mean_sle": 0.031,
                    "rmse_log10": 0.176,
                    "mean_mae_beans": 26.0,
                    "valid_rate": 0.98,
                },
                {
                    "arm": "tuned_1d",
                    "mean_sle": 0.026,
                    "rmse_log10": 0.161,
                    "mean_mae_beans": 23.0,
                    "valid_rate": 0.98,
                },
                {"arm": "opt_5d", "mean_sle": 0.024, "rmse_log10": 0.155, "mean_mae_beans": 21.5, "valid_rate": 0.98},
            ],
        },
        "halo_controller": {
            "train_steps": [0, 50, 100, 150, 200],
            "train_rewards": [-0.025, -0.021, -0.018, -0.015, -0.014],
            "seed_evals": [
                {"seed": 1, "base_sle": 0.020, "trained_sle": 0.014},
                {"seed": 2, "base_sle": 0.021, "trained_sle": 0.015},
                {"seed": 3, "base_sle": 0.019, "trained_sle": 0.013},
            ],
        },
    }
    written = write_report_bundle(bundle, tmp_path / "report_out")
    expected_keys = {
        "summary_json",
        "report_md",
        "pilot_fig",
        "part2_fig",
        "confirmatory_fig",
        "transfer_fig",
        "halo_fig",
    }
    assert expected_keys == set(written.keys())
    for key, path in written.items():
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty {key}: {path}"
        if key.endswith("_fig"):
            assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    md_text = written["report_md"].read_text(encoding="utf-8")
    assert "## Part 1: Pilot Exact Replay" in md_text
    assert "## Confirmatory Contrasts" in md_text
    assert "## Halo Async-GRPO Controller" in md_text


def test_review_regression_guards(tmp_path: Path) -> None:
    """Verify regression fixes across parser, BCa, Part 2/3, vllm_runner, and report."""
    # 1. Strict parser handles abort, stop_reason, and exhausted max_tokens.
    assert parse_positive_int("42", "abort").failure_reason == "truncated"
    assert parse_positive_int("42", None, stop_reason="length").failure_reason == "truncated"
    assert parse_positive_int("42", None, completion_tokens=24, max_tokens=24).failure_reason == "truncated"

    # 2. Constant non-zero difference returns superior + valid Wilcoxon p.
    bca_const = bca_paired_bootstrap([0.01, 0.01, 0.01, 0.01, 0.01], [0.05, 0.05, 0.05, 0.05, 0.05], n_boot=200)
    assert bca_const.verdict == "superior"
    assert bca_const.wilcoxon_p < 0.1

    # 3. 1D proposal spans full [0, t_cap] even with surrogate opt near 0.35; Jacobian matches unsorted input.
    multisets = enumerate_multisets(5, 5)
    grid = (0.0, 0.3, 0.7, 1.0, 1.3)
    allocs = np.asarray([multiset_to_temperatures(ms, grid) for ms in multisets], dtype=np.float64)
    t_true = np.array([0.10, 0.25, 0.55, 0.90, 1.15])
    losses = 0.01 + np.sum(0.05 * ((allocs - t_true[None, :]) ** 2), axis=1)
    surr = fit_quadratic_surrogate(allocs, losses)
    cands_1d = propose_1d_candidates(1.3, surr, n_candidates=20)
    assert max(c[0] for c in cands_1d) == pytest.approx(1.3)
    assert min(c[0] for c in cands_1d) == pytest.approx(0.0)

    x_unsorted = np.array([1.1, 0.2, 0.8, 0.4, 0.9], dtype=np.float64)
    analytic = surr.gradient(x_unsorted)
    eps = 1e-6
    fd = np.zeros(5, dtype=np.float64)
    for k in range(5):
        xp = x_unsorted.copy()
        xm = x_unsorted.copy()
        xp[k] += eps
        xm[k] -= eps
        fd[k] = (float(surr.predict(xp)) - float(surr.predict(xm))) / (2.0 * eps)
    assert np.allclose(analytic, fd, atol=1e-5)

    # evaluate_dev_val_candidates rejects missing draws instead of silently scoring fallback.
    with pytest.raises(ValueError, match="Incomplete dev_val draws"):
        evaluate_dev_val_candidates(
            [{"arm_id": "1d_00", "scene_id": "s0", "draw_idx": 0, "valid": True, "parsed_count": 50}],
            {"s0": 50.0},
            arm_vectors={"1d_00": (0.0,) * 5, "5d_00": (0.0, 0.3, 0.3, 0.7, 1.0)},
            arm_families={"1d_00": "1d", "5d_00": "5d"},
            fallback_count=50.0,
        )

    # 4. Part 2 rejects noise-only nomination when FE omnibus & CV & occlusion are flat.
    flat_meta = {
        f"f_{i:02d}": {"true_count": 100.0, "visible_fraction": 0.50, "occlusion_regime": "medium"} for i in range(10)
    }
    flat_records = [
        {"scene_id": f"f_{i:02d}", "T": t, "draw_idx": d, "valid": True, "parsed_count": 100}
        for i in range(10)
        for t in (0.0, 0.3, 0.7)
        for d in range(8)
    ]
    flat_p2 = fit_part2_hurdle(flat_records, flat_meta, grid=(0.0, 0.3, 0.7), n_folds=5, n_sim=50, seed=0)
    assert flat_p2.null_mechanism is True
    assert flat_p2.nominated_mix is None

    # 5. report.build_markdown_report handles valid_rate == 0.0 without TypeError.
    zero_valid_data = to_json_compatible(flat_p2)
    zero_valid_data["validity_model"]["observed_valid_rate_by_t"]["0.0"] = 0.0
    md = build_markdown_report({"part2": zero_valid_data})
    assert "0.000%" in md

    # 6. run_cli rejects multi-split manifest lacking target split instead of leaking all splits.
    img = _create_dummy_png(tmp_path / "img.png")
    bad_manifest = tmp_path / "bad_manifest.jsonl"
    bad_manifest.write_text(
        json.dumps({"scene_id": "pre_0", "split": "preflight", "image_path": str(img), "true_count": 50}) + "\n",
        encoding="utf-8",
    )
    bad_args = parse_args(
        [
            "--stage",
            "confirmatory",
            "--manifest",
            str(bad_manifest),
            "--output-dir",
            str(tmp_path / "bad_cli_out"),
            "--base-url",
            "http://127.0.0.1:9999",
        ]
    )
    with pytest.raises(ValueError, match="requires split 'confirmatory'"):
        asyncio.run(run_cli(bad_args))


def test_load_scene_manifest_relocated_absolute_image_path(tmp_path: Path) -> None:
    """load_scene_manifest must resolve relocated absolute paths to <manifest_dir>/images/<name>."""
    from competition.temp_alloc.serving.vllm_runner import load_scene_manifest  # noqa: PLC0415

    dataset_dir = tmp_path / "relocated_kubricount"
    img_dir = dataset_dir / "images"
    img_dir.mkdir(parents=True)
    local_img = _create_dummy_png(img_dir / "sample_reloc.png")
    manifest = dataset_dir / "private_scene_manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "scene_id": "k_reloc_0",
                "split": "kubricount_transfer",
                "image_path": "/other/machine/path/kubricount_transfer/images/sample_reloc.png",
                "true_count": 12,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_scene_manifest(manifest, split_filter=None)
    assert len(loaded) == 1
    assert loaded[0]["image_path"] == str(local_img)
