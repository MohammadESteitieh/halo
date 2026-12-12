"""Regression tests for dataset-specific counting prompts in Phase 4 transfer evaluation."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from competition.temp_alloc.tests.test_halo_env import _install_torchless_halo_stubs

_install_torchless_halo_stubs()

from competition.temp_alloc.compute import run_phase4_halo  # noqa: E402
from competition.temp_alloc.halo_env import dataset_builder, eval_controller  # noqa: E402
from competition.temp_alloc.halo_env.environment import (  # noqa: E402
    VLM_GUESS_PROMPT,
    TemperatureAllocationEnvironment,
)

OBJECT_PROMPT = "Count the visible objects on the tabletop. Return one positive integer and nothing else."


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _object_row(tmp_path: Path) -> dict[str, Any]:
    image_path = tmp_path / "objects.png"
    Image.new("RGB", (32, 32), color=(30, 50, 70)).save(image_path)
    return {
        "scene_id": "kubri_scene_1",
        "image_path": str(image_path),
        "answer": "7",
        "fallback_count": 80.0,
        "fallback_source": "frozen_dev_pilot",
        "counting_task": "objects",
        "vlm_prompt": OBJECT_PROMPT,
        "prompt": dataset_builder.format_controller_prompt("kubri_scene_1", counting_task="objects"),
    }


def test_mixed_episodes_keep_object_and_jar_prompts_separate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    object_row = _object_row(tmp_path)
    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        prompt = body["messages"][0]["content"][1]["text"]
        guesses = {OBJECT_PROMPT: "7", VLM_GUESS_PROMPT: "100"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": guesses[prompt]}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2},
            },
        )

    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=transport, **kwargs))
    env = TemperatureAllocationEnvironment(vlm_base_url="http://vlm.local:8001", vlm_model="vlm")

    async def run() -> list[Any]:
        jar_row = {
            "scene_id": "jar_1",
            "image_path": object_row["image_path"],
            "answer": "100",
            "fallback_count": 80.0,
        }
        episode_ids, steps = await env.reset_async(
            [object_row["prompt"], dataset_builder.format_controller_prompt("jar_1")], [object_row, jar_row]
        )
        object_system = steps[0].observation[0]["content"]
        jar_system = steps[1].observation[0]["content"]
        assert "objects" in object_system
        assert "jar" not in object_system.lower() and "bean" not in object_system.lower()
        assert "jelly beans" in jar_system
        for _ in range(5):
            steps = await env.step_async(episode_ids, ['{"temperature": 0.4}'] * 2)
        return steps

    try:
        steps = asyncio.run(run())
        assert steps[0].trajectory.info["agg_estimate"] == pytest.approx(7.0)
        assert steps[1].trajectory.info["agg_estimate"] == pytest.approx(100.0)
        prompts = [request["messages"][0]["content"][1]["text"] for request in requests]
        assert prompts.count(OBJECT_PROMPT) == 5
        assert prompts.count(VLM_GUESS_PROMPT) == 5
    finally:
        env.close()


def test_object_episode_keeps_frozen_fallback_when_all_replies_are_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _object_row(tmp_path)
    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "0"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1},
            },
        )
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=transport, **kwargs))
    env = TemperatureAllocationEnvironment(vlm_base_url="http://vlm.local:8001", vlm_model="vlm")

    async def run() -> Any:
        episode_ids, _ = await env.reset_async([row["prompt"]], [row])
        for _ in range(5):
            steps = await env.step_async(episode_ids, ['{"temperature": 0.4}'])
        return steps[0].trajectory

    try:
        trajectory = asyncio.run(run())
        assert trajectory.info["agg_estimate"] == pytest.approx(80.0)
        assert trajectory.info["outcome/used_fallback"] == 1.0
        assert trajectory.info["valid_flags"] == [False] * 5
    finally:
        env.close()


def test_object_episode_requires_a_manifest_prompt(tmp_path: Path) -> None:
    row = _object_row(tmp_path)
    del row["vlm_prompt"]
    env = TemperatureAllocationEnvironment(vlm_base_url="http://vlm.local:8001", vlm_model="vlm")
    try:
        with pytest.raises(ValueError, match="vlm_prompt"):
            asyncio.run(env.reset_async([row["prompt"]], [row]))
    finally:
        env.close()


def test_kubricount_evaluator_passes_prompts_to_both_model_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _object_row(tmp_path)
    dataset_path = tmp_path / "kubricount_transfer.jsonl"
    _write_jsonl(dataset_path, [row])
    controller_requests: list[dict[str, Any]] = []
    vlm_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.host == "ctrl.local":
            controller_requests.append(body)
            reply = '{"temperature": 0.4}'
        else:
            vlm_requests.append(body)
            reply = "7" if body["messages"][0]["content"][1]["text"] == OBJECT_PROMPT else "0"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 2},
            },
        )

    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=transport, **kwargs))
    for model in ("base-controller", "trained-controller"):
        baseline_files = (
            {"base": tmp_path / "base-controller" / "episodes.jsonl"} if model == "trained-controller" else None
        )
        summary = asyncio.run(
            eval_controller.evaluate_controller(
                dataset_path=dataset_path,
                controller_url="http://ctrl.local:8000",
                controller_model=model,
                vlm_url="http://vlm.local:8001",
                vlm_model="vlm",
                output_dir=tmp_path / model,
                split_name="kubricount_transfer",
                seeds=(0, 1, 2),
                baseline_files=baseline_files,
            )
        )
        assert summary["overall"]["n_episodes"] == 3
        assert summary["overall"]["valid_vlm_rate"] == 1.0
        assert summary["overall"]["fallback_rate"] == 0.0
        assert summary["overall"]["mse_log10"] == pytest.approx(0.0)
        assert set(summary["per_seed"]) == {"0", "1", "2"}
        if baseline_files:
            contrast = summary["paired_contrasts"]["base"]["whole_scene_mean"]
            assert contrast["n_scenes"] == 1
            assert contrast["mean_diff"] == pytest.approx(0.0)
    assert len(vlm_requests) == 30
    assert {request["model"] for request in controller_requests} == {"base-controller", "trained-controller"}
    for request in controller_requests:
        for message in request["messages"]:
            assert "jelly beans" not in message["content"]
            assert "jar scene" not in message["content"]
        assert "objects" in request["messages"][0]["content"]


def test_legacy_kubricount_jsonl_is_rejected_before_server_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _object_row(tmp_path)
    row.pop("counting_task")
    row.pop("vlm_prompt")
    dataset_path = tmp_path / "old_kubricount.jsonl"
    _write_jsonl(dataset_path, [row])

    def reject_client(**kwargs: Any) -> None:
        pytest.fail("Legacy data must be rejected before opening model clients")

    monkeypatch.setattr(httpx, "AsyncClient", reject_client)
    with pytest.raises(ValueError, match="[Rr]ebuild|counting_task|vlm_prompt"):
        asyncio.run(
            eval_controller.evaluate_controller(
                dataset_path=dataset_path,
                controller_url="http://ctrl.local:8000",
                controller_model="ctrl",
                vlm_url="http://vlm.local:8001",
                vlm_model="vlm",
                output_dir=tmp_path / "out",
                split_name="kubricount_transfer",
                seeds=(0, 1, 2),
            )
        )


def test_kubricount_rejects_incompatible_baselines_before_server_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests
) -> None:
    first_row = _object_row(tmp_path)
    rows = [first_row, {**first_row, "scene_id": "kubri_scene_2"}]
    dataset_path = tmp_path / "kubricount.jsonl"
    _write_jsonl(dataset_path, rows)
    baseline_records = [
        {
            "arm": "controller",
            "scene_id": row["scene_id"],
            "seed": seed,
            "truth": float(row["answer"]),
            "fallback_count": row["fallback_count"],
            "fallback_source": row["fallback_source"],
            "counting_task": row["counting_task"],
            "vlm_prompt": row["vlm_prompt"],
            "episode_invalid": False,
            "loss_log10_sq": 0.0,
        }
        for row in rows
        for seed in (0, 1, 2)
    ]

    def reject_client(**kwargs: Any) -> None:
        pytest.fail("Incompatible baselines must be rejected before opening model clients")

    monkeypatch.setattr(httpx, "AsyncClient", reject_client)
    cases = (
        ("legacy_jar", {"counting_task": "jelly_beans", "vlm_prompt": VLM_GUESS_PROMPT}, ()),
        ("missing_metadata", {}, ("counting_task", "vlm_prompt", "fallback_count", "fallback_source")),
        ("different_prompt", {"vlm_prompt": "Count only the red objects."}, ()),
        ("different_fallback", {"fallback_count": 7.0}, ()),
        ("different_fallback_source", {"fallback_source": "evaluation_labels"}, ()),
        ("different_truth", {"truth": 8.0}, ()),
        ("missing_seed", {}, ("seed",)),
        ("missing_scene_id", {}, ("scene_id",)),
        ("missing_seed_coverage", {}, ()),
        ("missing_scene_coverage", {}, ()),
        ("loss_mapping", {}, ()),
    )
    for case_name, updates, removed_keys in cases:
        with subtests.test(case=case_name):
            records = [dict(record) for record in baseline_records]
            records[0].update(updates)
            for key in removed_keys:
                records[0].pop(key)
            if case_name == "missing_seed_coverage":
                records = [record for record in records if record["seed"] != 2]
            elif case_name == "missing_scene_coverage":
                records = [record for record in records if record["scene_id"] != "kubri_scene_2"]
            baseline_path = tmp_path / f"{case_name}.jsonl"
            if case_name == "loss_mapping":
                baseline_path.write_text(json.dumps({row["scene_id"]: 0.0 for row in rows}), encoding="utf-8")
            else:
                _write_jsonl(baseline_path, records)
            with pytest.raises(ValueError, match="[Bb]aseline|scene_id|seed|[Kk]ubri"):
                asyncio.run(
                    eval_controller.evaluate_controller(
                        dataset_path=dataset_path,
                        controller_url="http://ctrl.local:8000",
                        controller_model="ctrl",
                        vlm_url="http://vlm.local:8001",
                        vlm_model="vlm",
                        output_dir=tmp_path / f"out_{case_name}",
                        split_name="kubricount_transfer",
                        seeds=(0, 1, 2),
                        baseline_files={"base": baseline_path},
                    )
                )


def test_rebuilt_transfer_rows_preserve_prompt_and_never_fit_fallback_to_eval_truth(tmp_path: Path) -> None:
    benchmark_dir, kubricount_dir = tmp_path / "benchmark", tmp_path / "kubricount"
    benchmark_rows = [
        {"scene_id": split, "split": split, "true_count": count, "image_path": f"{split}.png"}
        for split, count in (
            ("dev_pilot", 80),
            ("halo_train", 100),
            ("dev_val", 120),
            ("confirmatory", 140),
            ("ood_transfer", 160),
        )
    ]
    _write_jsonl(benchmark_dir / "private_scene_manifest.jsonl", benchmark_rows)
    kubri_row = {
        "scene_id": "kubri_1",
        "split": "kubricount_transfer",
        "true_count": 7,
        "image_path": "objects.png",
        "prompt": OBJECT_PROMPT,
    }
    records = []
    for index, truth in enumerate((7, 700)):
        kubri_row["true_count"] = truth
        _write_jsonl(kubricount_dir / "private_scene_manifest.jsonl", [kubri_row])
        paths, fallback = run_phase4_halo.build_phase4_datasets(
            benchmark_dir=benchmark_dir,
            kubricount_dir=kubricount_dir,
            datasets_dir=tmp_path / f"dataset_{index}",
            t_cap=1.3,
            max_turns=5,
            allow_partial=True,
        )
        assert fallback == pytest.approx(80.0)
        record = json.loads(paths["kubricount_transfer"].read_text())
        assert record["counting_task"] == "objects"
        assert record["vlm_prompt"] == OBJECT_PROMPT
        assert record["fallback_count"] == pytest.approx(80.0)
        assert record["fallback_source"] == "frozen_dev_pilot"
        assert "objects" in record["prompt"]
        assert "jelly beans" not in record["prompt"]
        assert record.pop("answer") == str(truth)
        records.append(record)
    assert records[0] == records[1]


def test_invalid_kubricount_controller_episode_preserves_records_without_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _object_row(tmp_path)
    dataset_path = tmp_path / "kubricount.jsonl"
    baseline_path = tmp_path / "baseline.jsonl"
    output_dir = tmp_path / "out"
    _write_jsonl(dataset_path, [row])
    _write_jsonl(
        baseline_path,
        [
            {
                "arm": "controller",
                "seed": seed,
                "scene_id": row["scene_id"],
                "truth": 7.0,
                "fallback_count": 80.0,
                "fallback_source": "frozen_dev_pilot",
                "counting_task": "objects",
                "vlm_prompt": OBJECT_PROMPT,
                "episode_invalid": False,
                "loss_log10_sq": 0.0,
            }
            for seed in (0, 1, 2)
        ],
    )
    vlm_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_requests
        reply = '{"temperature": 0.4}'
        if request.url.host == "vlm.local":
            vlm_requests += 1
            if vlm_requests == 1:
                return httpx.Response(400, text="invalid image request")
            reply = "7"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2},
            },
        )

    def reject_comparison(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Invalid controller episodes must be rejected before paired comparisons")

    client_type = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(transport=transport, **kwargs))
    monkeypatch.setattr(eval_controller, "paired_bca_bootstrap", reject_comparison)
    with pytest.raises(ValueError, match="valid controller episodes"):
        asyncio.run(
            eval_controller.evaluate_controller(
                dataset_path=dataset_path,
                controller_url="http://ctrl.local:8000",
                controller_model="ctrl",
                vlm_url="http://vlm.local:8001",
                vlm_model="vlm",
                output_dir=output_dir,
                split_name="kubricount_transfer",
                seeds=(0, 1, 2),
                baseline_files={"base": baseline_path},
            )
        )
    episodes = [json.loads(line) for line in (output_dir / "episodes.jsonl").read_text().splitlines()]
    assert len(episodes) == 3
    assert sum(episode["episode_invalid"] for episode in episodes) == 1
    assert not (output_dir / "summary.json").exists()


def test_baseline_losses_load_evaluator_jsonl_and_legacy_formats(tmp_path: Path, subtests) -> None:
    cases = (
        (
            "episodes.jsonl",
            '{"scene_id":"s1","seed":0,"loss_log10_sq":0.25}\n{"scene_id":"s1","seed":1,"loss_log10_sq":0.5}\n',
            {(0, "s1"): 0.25, (1, "s1"): 0.5},
        ),
        ("single.jsonl", '{"scene_id":"s1","seed":0,"loss_log10_sq":0.25}\n', {(0, "s1"): 0.25}),
        (
            "array.json",
            '[{"scene_id":"s1","seed":0,"outcome/loss_log10_sq":0.25},'
            '{"scene_id":"s2","agg_estimate":10,"truth":100}]',
            {(0, "s1"): 0.25, (None, "s2"): 1.0},
        ),
        ("mapping.json", '{"s1":0.25,"s2":0.5}', {(None, "s1"): 0.25, (None, "s2"): 0.5}),
    )
    for filename, content, expected in cases:
        with subtests.test(filename=filename):
            path = tmp_path / filename
            path.write_text(content, encoding="utf-8")
            assert eval_controller.load_baseline_losses(path) == expected


def test_baseline_losses_reject_invalid_episode_data(tmp_path: Path, subtests) -> None:
    path = tmp_path / "invalid.json"
    for content in (
        "[7]",
        '[{"seed":0,"loss_log10_sq":0.25}]',
        '[{"scene_id":"s1","seed":0,"loss_log10_sq":NaN}]',
        '[{"scene_id":"s1","seed":0,"loss_log10_sq":-0.25}]',
        '[{"scene_id":"s1","seed":0,"loss_log10_sq":0.25},{"scene_id":"s1","seed":0,"loss_log10_sq":0.5}]',
    ):
        with subtests.test(content=content):
            path.write_text(content, encoding="utf-8")
            with pytest.raises(ValueError):
                eval_controller.load_baseline_losses(path)


def test_evaluation_refuses_to_overwrite_prior_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests
) -> None:
    dataset_path = tmp_path / "kubricount.jsonl"
    _write_jsonl(dataset_path, [_object_row(tmp_path)])

    def reject_client(**kwargs: Any) -> None:
        pytest.fail("Existing results must be protected before model requests")

    monkeypatch.setattr(httpx, "AsyncClient", reject_client)
    for name in ("episodes.jsonl", "summary.json"):
        with subtests.test(existing=name):
            output_dir = tmp_path / name.removesuffix(".jsonl").removesuffix(".json")
            output_dir.mkdir()
            existing = output_dir / name
            original = b"prior result must remain unchanged\n"
            existing.write_bytes(original)
            with pytest.raises(FileExistsError, match="new directory"):
                asyncio.run(
                    eval_controller.evaluate_controller(
                        dataset_path=dataset_path,
                        controller_url="http://ctrl.local:8000",
                        controller_model="ctrl",
                        vlm_url="http://vlm.local:8001",
                        vlm_model="vlm",
                        output_dir=output_dir,
                        split_name="kubricount_transfer",
                        seeds=(0, 1, 2),
                    )
                )
            assert existing.read_bytes() == original
            assert list(output_dir.iterdir()) == [existing]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
