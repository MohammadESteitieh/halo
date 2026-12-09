"""Unit and full local mock-HTTP E2E tests for the turnkey Phase 3 GPU pipeline."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from competition.temp_alloc.compute import hf_jobs_runner, modal_runner, run_phase3_pipeline
from competition.temp_alloc.compute.hf_jobs_runner import VLLM_HALO_IMAGE, build_hf_job_spec
from competition.temp_alloc.compute.modal_runner import build_modal_pipeline_command

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_unique_png(path: Path, color: tuple[int, int, int]) -> str:
    """Write a lossless RGB PNG with a unique color and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), color=color)
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_mock_manifests(tmp_path: Path) -> tuple[Path, Path, dict[str, int]]:
    """Create disjoint benchmark splits and a KubriCount manifest with unique lossless PNGs."""
    images_dir = tmp_path / "images"
    split_specs: list[tuple[str, int, list[int], list[float]]] = [
        ("preflight", 4, [40, 85, 140, 260], [0.80, 0.58, 0.35, 0.72]),
        ("dev_pilot", 6, [30, 65, 110, 175, 240, 330], [0.82, 0.75, 0.58, 0.50, 0.36, 0.28]),
        ("dev_val", 4, [35, 95, 180, 290], [0.78, 0.60, 0.42, 0.31]),
        ("confirmatory", 6, [28, 72, 125, 190, 260, 350], [0.85, 0.74, 0.56, 0.48, 0.38, 0.29]),
        ("ood_transfer", 3, [50, 150, 310], [0.76, 0.52, 0.33]),
    ]

    sha_to_truth: dict[str, int] = {}
    bench_rows: list[dict[str, Any]] = []
    color_idx = 1
    for split, count_n, truths, vis_fracs in split_specs:
        for i in range(count_n):
            scene_id = f"{split}_{i:03d}"
            img_path = images_dir / f"{scene_id}.png"
            color = ((color_idx * 37) % 251, (color_idx * 73) % 251, (color_idx * 113) % 251)
            color_idx += 1
            sha = _write_unique_png(img_path, color)
            truth = truths[i]
            sha_to_truth[sha] = truth
            bench_rows.append(
                {
                    "scene_id": scene_id,
                    "split": split,
                    "image_path": str(img_path),
                    "image_sha256": sha,
                    "true_count": truth,
                    "visible_fraction": vis_fracs[i],
                }
            )

    bench_manifest = tmp_path / "private_scene_manifest.jsonl"
    bench_manifest.write_text("\n".join(json.dumps(r) for r in bench_rows) + "\n", encoding="utf-8")

    kubri_rows: list[dict[str, Any]] = []
    for i, truth in enumerate((45, 130, 275)):
        scene_id = f"kubri_{i:03d}"
        img_path = images_dir / f"{scene_id}.png"
        color = ((color_idx * 41) % 251, (color_idx * 89) % 251, (color_idx * 127) % 251)
        color_idx += 1
        sha = _write_unique_png(img_path, color)
        sha_to_truth[sha] = truth
        kubri_rows.append(
            {
                "scene_id": scene_id,
                "split": "kubricount_transfer",
                "image_path": str(img_path),
                "image_sha256": sha,
                "true_count": truth,
                "visible_fraction": 0.65,
            }
        )

    kubri_manifest = tmp_path / "kubricount_manifest.jsonl"
    kubri_manifest.write_text("\n".join(json.dumps(r) for r in kubri_rows) + "\n", encoding="utf-8")
    return bench_manifest, kubri_manifest, sha_to_truth


class _MockOpenAIServer:
    """Threaded local HTTP mock OpenAI/vLLM server recording requests and payload checks."""

    def __init__(
        self,
        *,
        model_id: str,
        sha_to_truth: dict[str, int],
        response_fn: Callable[[int, float, int, dict[str, Any]], tuple[str, str]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.sha_to_truth = sha_to_truth
        self.response_fn = response_fn
        self.lock = threading.Lock()
        self.post_count = 0
        self.seen_temperatures: list[float] = []
        self.seen_chat_template_kwargs: list[Any] = []
        self.decoding_violations: list[str] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> _MockOpenAIServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                elif self.path == "/v1/models":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"data": [{"id": outer.model_id}]}).encode("utf-8"))
                elif self.path == "/version":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"version": "0.32.0-mock"}).encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                temp = float(body.get("temperature", 0.0))
                seed = int(body.get("seed", 0))

                violations: list[str] = []
                if body.get("top_k") != -1:
                    violations.append(f"top_k={body.get('top_k')!r}")
                if body.get("min_p") != 0.0:
                    violations.append(f"min_p={body.get('min_p')!r}")
                if body.get("repetition_penalty") != 1.0:
                    violations.append(f"repetition_penalty={body.get('repetition_penalty')!r}")
                if body.get("top_p") != 1.0:
                    violations.append(f"top_p={body.get('top_p')!r}")
                if body.get("max_tokens") != 24:
                    violations.append(f"max_tokens={body.get('max_tokens')!r}")

                img_url = ""
                for part in body["messages"][0]["content"]:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        img_url = part["image_url"]["url"]
                        break
                raw_b64 = img_url.split(",", 1)[1]
                sha = hashlib.sha256(base64.b64decode(raw_b64)).hexdigest()
                truth = outer.sha_to_truth[sha]

                if outer.response_fn is not None:
                    text, finish_reason = outer.response_fn(truth, temp, seed, body)
                else:
                    rng = random.Random(f"{outer.model_id}|{sha}|{temp:.4f}|{seed}")
                    bias = 0.05 * (0.4 - temp)
                    sd = 0.015 + 0.07 * temp
                    guess = max(1, round(truth * (10.0 ** rng.gauss(bias, sd))))
                    text = str(guess)
                    finish_reason = "stop"

                with outer.lock:
                    outer.post_count += 1
                    outer.seen_temperatures.append(temp)
                    outer.seen_chat_template_kwargs.append(body.get("chat_template_kwargs"))
                    outer.decoding_violations.extend(violations)

                resp_obj = {
                    "id": f"mock-{outer.post_count}",
                    "model": body.get("model", outer.model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {"prompt_tokens": 580, "completion_tokens": 3},
                }
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp_obj).encode("utf-8"))

        class _BigQueueServer(ThreadingHTTPServer):
            request_queue_size = 128

        self._server = _BigQueueServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def test_compute_package_avoids_eager_modal_import() -> None:
    """Importing competition.temp_alloc.compute must never eagerly import modal."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import competition.temp_alloc.compute as c; "
            "assert 'modal' not in sys.modules; "
            "assert hasattr(c, 'execute_phase3_pipeline')",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[3])},
    )
    assert proc.returncode == 0, proc.stderr


def test_phase3_pipeline_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run validates manifests, prints planned vLLM commands and stages, and writes no stage outputs."""
    bench_manifest, kubri_manifest, _ = _build_mock_manifests(tmp_path)
    out_dir = tmp_path / "dry_out"

    rc = run_phase3_pipeline.main(
        [
            "--benchmark-manifest",
            str(bench_manifest),
            "--kubricount-manifest",
            str(kubri_manifest),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "dry_run"
    assert plan["primary_model"] == "Qwen/Qwen3-VL-30B-A3B-Instruct"
    assert plan["transfer_model"] == "google/gemma-4-26B-A4B-it"
    assert plan["primary_vllm_command"][:3] == ["vllm", "serve", "Qwen/Qwen3-VL-30B-A3B-Instruct"]
    assert "--mm-processor-kwargs" in plan["primary_vllm_command"]
    assert plan["transfer_vllm_command"][:3] == ["vllm", "serve", "google/gemma-4-26B-A4B-it"]
    assert [s["stage"] for s in plan["stages"]] == [
        "preflight",
        "pilot",
        "dev_val_search",
        "confirmatory",
        "ood_transfer",
        "kubricount_transfer",
        "gemma4_transfer",
    ]
    assert plan["stages"][-1]["disable_thinking"] is True
    assert not (out_dir / "stages").exists()

    rc_skip = run_phase3_pipeline.main(
        [
            "--benchmark-manifest",
            str(bench_manifest),
            "--output-dir",
            str(out_dir),
            "--skip-gemma4",
            "--dry-run",
        ]
    )
    assert rc_skip == 0
    plan_skip = json.loads(capsys.readouterr().out)
    assert plan_skip["skip_gemma4"] is True
    assert plan_skip["transfer_vllm_command"] is None
    assert "gemma4_transfer" not in [s["stage"] for s in plan_skip["stages"]]
    assert "kubricount_transfer" not in [s["stage"] for s in plan_skip["stages"]]


def test_modal_and_hf_pipeline_command_generation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Modal and HF Jobs runners build valid Phase 3 pipeline commands while preserving legacy modes."""
    assert os.environ.get("MODAL_IMAGE_BUILDER_VERSION") == "2025.06"
    assert hasattr(modal_runner, "run_phase3_pipeline")

    modal_cmd = build_modal_pipeline_command(
        benchmark_manifest="/mnt/halo/benchmark/private_scene_manifest.jsonl",
        kubricount_manifest="/mnt/halo/kubricount_transfer/private_scene_manifest.jsonl",
        output_dir="/mnt/halo/outputs/phase3",
        skip_gemma4=True,
        extra_args=["--max-concurrency", "8"],
    )
    assert modal_cmd[:3] == ["python3", "-m", "competition.temp_alloc.compute.run_phase3_pipeline"]
    assert "--benchmark-manifest" in modal_cmd
    assert "--kubricount-manifest" in modal_cmd
    assert "--resume" in modal_cmd
    assert "--skip-gemma4" in modal_cmd
    assert modal_cmd[-2:] == ["--max-concurrency", "8"]

    monkeypatch.setattr(sys, "argv", ["modal_runner", "--pipeline", "--skip-gemma4"])
    assert modal_runner._cli() == 0
    cli_line = capsys.readouterr().out.strip()
    assert "competition.temp_alloc.compute.run_phase3_pipeline" in cli_line
    assert "--skip-gemma4" in cli_line

    hf_spec = build_hf_job_spec(
        stage="phase3",
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        bucket_source="Riseify/halo-runs",
        flavor="h200",
        timeout="8h",
        mode="pipeline",
        kubricount_manifest="/outputs/kubricount_transfer/private_scene_manifest.jsonl",
        extra_args=["--shuffle-seed", "7"],
    )
    assert hf_spec.image == VLLM_HALO_IMAGE
    assert hf_spec.name == "halo-temp-alloc-phase3-pipeline"
    assert "HF_TOKEN" not in hf_spec.env
    assert "competition.temp_alloc.compute.run_phase3_pipeline" in hf_spec.command[2]
    assert "--kubricount-manifest" in hf_spec.command[2]
    assert "--resume" in hf_spec.command[2]
    assert "--shuffle-seed 7" in hf_spec.command[2]

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hf_jobs_runner",
            "--mode",
            "pipeline",
            "--bucket",
            "Riseify/halo-runs",
            "--dry-run",
        ],
    )
    assert hf_jobs_runner._cli() == 0
    hf_json = json.loads(capsys.readouterr().out)
    assert hf_json["image"] == VLLM_HALO_IMAGE
    assert "run_phase3_pipeline" in hf_json["command"][2]


def test_phase3_pipeline_e2e_and_resume_idempotency(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full local HTTP mock server E2E run + --resume idempotency across all 7 stages and report bundle."""
    bench_manifest, kubri_manifest, sha_to_truth = _build_mock_manifests(tmp_path)
    out_dir = tmp_path / "phase3_run"

    with (
        _MockOpenAIServer(model_id="Qwen/Qwen3-VL-30B-A3B-Instruct", sha_to_truth=sha_to_truth) as primary_srv,
        _MockOpenAIServer(model_id="google/gemma-4-26B-A4B-it", sha_to_truth=sha_to_truth) as transfer_srv,
    ):
        argv_base = [
            "--benchmark-manifest",
            str(bench_manifest),
            "--kubricount-manifest",
            str(kubri_manifest),
            "--output-dir",
            str(out_dir),
            "--primary-base-url",
            primary_srv.base_url,
            "--transfer-base-url",
            transfer_srv.base_url,
            "--max-concurrency",
            "16",
            "--draws-per-setting",
            "8",
            "--preflight-draws",
            "4",
            "--b-eval",
            "20",
            "--n-boot",
            "400",
            "--part2-n-sim",
            "40",
            "--shuffle-seed",
            "0",
        ]

        # First full run.
        rc1 = run_phase3_pipeline.main(argv_base)
        assert rc1 == 0
        summary1 = json.loads(capsys.readouterr().out)
        assert summary1["mode"] == "executed"
        assert summary1["selected_t_cap"] == 1.3
        assert summary1["selected_grid"] == [0.0, 0.3, 0.7, 1.0, 1.3]
        assert summary1["halo_eval_status"] == "pending"
        for stage in (
            "preflight",
            "pilot",
            "dev_val_search",
            "confirmatory",
            "ood_transfer",
            "kubricount_transfer",
            "gemma4_transfer",
        ):
            assert summary1["stage_status"][stage] == "executed"

        # Verify unconfounded decoding settings and Gemma 4 enable_thinking=False.
        assert not primary_srv.decoding_violations
        assert not transfer_srv.decoding_violations
        assert all(kw is None for kw in primary_srv.seen_chat_template_kwargs)
        assert transfer_srv.post_count > 0
        assert all(kw == {"enable_thinking": False} for kw in transfer_srv.seen_chat_template_kwargs)

        # Verify frozen artifacts.
        prereg = json.loads((out_dir / "preregistered_freeze.json").read_text(encoding="utf-8"))
        assert prereg["selected_t_cap"] == 1.3
        assert prereg["selected_grid"] == [0.0, 0.3, 0.7, 1.0, 1.3]
        assert prereg["part3_surrogate"]["b_eval_1d"] == 20
        assert prereg["part3_surrogate"]["b_eval_5d"] == 20
        assert prereg["power_analysis"]["n_conf_available"] == 6
        assert prereg["power_analysis"]["min_n"] == 60
        assert prereg["power_analysis"]["max_n"] == 150

        cands = json.loads((out_dir / "candidates_dev_val.json").read_text(encoding="utf-8"))
        assert len(cands["candidates_1d"]) == 20
        assert len(cands["candidates_5d"]) == 20

        dv_freeze = json.loads((out_dir / "dev_val_freeze.json").read_text(encoding="utf-8"))
        assert len(dv_freeze["t_star_1d"]) == 5
        assert len(dv_freeze["t_star_5d"]) == 5
        assert isinstance(dv_freeze["b_hat"], float)

        conf_arms = json.loads((out_dir / "confirmatory_arms.json").read_text(encoding="utf-8"))
        for req_arm in ("1_greedy", "5_greedy", "tuned_1d", "opt_5d", "dev_selected"):
            assert req_arm in conf_arms["fixed_arms"]
        assert conf_arms["include_random_mix"] is True
        assert conf_arms["include_oracle_closest"] is True

        bundle1 = json.loads((out_dir / "results_bundle.json").read_text(encoding="utf-8"))
        assert "halo_controller" not in bundle1
        assert bundle1["metadata"]["halo_eval_status"] == "pending"
        contrasts = bundle1["confirmatory_contrasts"]
        assert contrasts[0]["name"] == "5D vs 1D (Primary)"
        assert contrasts[0]["holm_p"] is None
        assert all(c["holm_p"] is not None and 0.0 <= c["holm_p"] <= 1.0 for c in contrasts[1:])
        assert set(bundle1["transfer"].keys()) == {
            "ood_transfer",
            "kubricount_transfer",
            "gemma4_frozen_transfer",
        }

        report_dir = out_dir / "report"
        report_md = (report_dir / "report.md").read_text(encoding="utf-8")
        assert "## Part 1: Pilot Exact Replay" in report_md
        assert "## Part 2: Hurdle Mechanism Analysis" in report_md
        assert "## Part 3: Surrogate & `dev_val` Frozen Allocations" in report_md
        assert "## Confirmatory Contrasts" in report_md
        assert "## Transfer Benchmarks" in report_md
        assert "Halo Async-GRPO Controller" not in report_md

        for png_name in (
            "pilot_allocations.png",
            "part2_error_and_occlusion.png",
            "confirmatory_forest.png",
            "transfer_benchmarks.png",
        ):
            png_path = report_dir / png_name
            assert png_path.exists()
            assert png_path.read_bytes().startswith(_PNG_MAGIC)
        assert not (report_dir / "halo_controller.png").exists()

        # Second run with --resume must make ZERO new HTTP requests and reproduce identical freezes/contrasts.
        primary_calls_after_run1 = primary_srv.post_count
        transfer_calls_after_run1 = transfer_srv.post_count

        rc2 = run_phase3_pipeline.main([*argv_base, "--resume"])
        assert rc2 == 0
        summary2 = json.loads(capsys.readouterr().out)
        assert primary_srv.post_count == primary_calls_after_run1
        assert transfer_srv.post_count == transfer_calls_after_run1
        for stage in (
            "preflight",
            "pilot",
            "dev_val_search",
            "confirmatory",
            "ood_transfer",
            "kubricount_transfer",
            "gemma4_transfer",
        ):
            assert summary2["stage_status"][stage] == "skipped_resumed"

        bundle2 = json.loads((out_dir / "results_bundle.json").read_text(encoding="utf-8"))
        assert bundle2["confirmatory_contrasts"] == bundle1["confirmatory_contrasts"]
        assert bundle2["part3"]["t_star_1d"] == bundle1["part3"]["t_star_1d"]
        assert bundle2["part3"]["t_star_5d"] == bundle1["part3"]["t_star_5d"]
        assert bundle2["part3"]["b_hat"] == bundle1["part3"]["b_hat"]


def test_phase3_preflight_fallback_grid_propagates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When T=1.3 fails preflight validity, T_cap=1.2 and grid {0,0.3,0.7,1.0,1.2} freeze for all stages."""
    bench_manifest, _, sha_to_truth = _build_mock_manifests(tmp_path)
    out_dir = tmp_path / "fallback_run"

    def _fail_at_1_3(truth: int, temp: float, seed: int, _body: dict[str, Any]) -> tuple[str, str]:
        if temp >= 1.29:
            return "not a number", "length"
        rng = random.Random(f"fb|{truth}|{temp:.4f}|{seed}")
        guess = max(1, round(truth * (10.0 ** rng.gauss(0.0, 0.02 + 0.06 * temp))))
        return str(guess), "stop"

    with _MockOpenAIServer(
        model_id="Qwen/Qwen3-VL-30B-A3B-Instruct",
        sha_to_truth=sha_to_truth,
        response_fn=_fail_at_1_3,
    ) as primary_srv:
        rc = run_phase3_pipeline.main(
            [
                "--benchmark-manifest",
                str(bench_manifest),
                "--output-dir",
                str(out_dir),
                "--primary-base-url",
                primary_srv.base_url,
                "--skip-gemma4",
                "--draws-per-setting",
                "6",
                "--preflight-draws",
                "4",
                "--b-eval",
                "4",
                "--n-boot",
                "200",
                "--part2-n-sim",
                "30",
            ]
        )
        assert rc == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["selected_t_cap"] == 1.2
        assert summary["selected_grid"] == [0.0, 0.3, 0.7, 1.0, 1.2]

        pilot_manifest = json.loads((out_dir / "stages" / "pilot_manifest.json").read_text(encoding="utf-8"))
        assert pilot_manifest["grid"] == [0.0, 0.3, 0.7, 1.0, 1.2]
        dv_freeze = json.loads((out_dir / "dev_val_freeze.json").read_text(encoding="utf-8"))
        assert max(dv_freeze["t_star_1d"]) <= 1.2
        assert max(dv_freeze["t_star_5d"]) <= 1.2


def test_bias_corrected_1d_preserves_fallback_on_invalid_scenes() -> None:
    """Fallback scenes under tuned_1d stay pinned to fallback_count under bias_corrected_1d."""
    scenes = [
        {"scene_id": "s_valid", "true_count": 100},
        {"scene_id": "s_fallback", "true_count": 100},
    ]
    draws: list[dict[str, Any]] = []
    for d_idx in range(5):
        draws.append(
            {
                "arm_id": "tuned_1d",
                "scene_id": "s_valid",
                "draw_idx": d_idx,
                "valid": True,
                "parsed_count": 100,
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "latency_ms": 5.0,
            }
        )
        draws.append(
            {
                "arm_id": "tuned_1d",
                "scene_id": "s_fallback",
                "draw_idx": d_idx,
                "valid": False,
                "parsed_count": None,
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "latency_ms": 5.0,
            }
        )
    fallback_count = 75.0
    b_hat = 0.25
    scene_ids, scored = run_phase3_pipeline._score_stage_arms(
        draws,
        scenes,
        fixed_arms={"tuned_1d": [0.3] * 5},
        fallback_count=fallback_count,
        b_hat=b_hat,
    )
    valid_idx = scene_ids.index("s_valid")
    fb_idx = scene_ids.index("s_fallback")
    bc = scored["bias_corrected_1d"]
    assert bc.scene_estimates[valid_idx] == pytest.approx(100.0 * (10.0 ** (-b_hat)))
    assert bc.scene_estimates[fb_idx] == pytest.approx(fallback_count)
    assert bool(bc.scene_used_fallback[fb_idx]) is True

