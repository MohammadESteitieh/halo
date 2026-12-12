"""Comprehensive CPU tests for Phase 5 counting_orchestrator env, datasets, YAML, and eval."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib.util
import inspect
import json
import math
import statistics
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _stub_package(name: str) -> types.ModuleType:
    parts = name.split(".")
    for idx in range(1, len(parts) + 1):
        full = ".".join(parts[:idx])
        if full not in sys.modules:
            mod = types.ModuleType(full)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[full] = mod
            if idx > 1:
                setattr(sys.modules[".".join(parts[: idx - 1])], parts[idx - 1], mod)
    return sys.modules[name]


def _install_torchless_halo_stubs() -> None:
    if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
        return
    for pkg in (
        "torch",
        "torch.distributed",
        "transformers",
        "transformers.integrations",
        "transformers.integrations.hub_kernels",
        "transformers.utils",
        "trl",
        "datasets",
        "ray",
        "ray.exceptions",
        "pyarrow",
        "ruamel",
        "ruamel.yaml",
        "openai",
        "openai.types",
        "openai.types.chat",
        "pydantic",
        "aiohttp",
        "backoff",
        "jinja2",
        "requests",
        "requests.adapters",
        "urllib3",
        "urllib3.util",
        "urllib3.util.retry",
        "mcp",
        "mcp.client",
        "mcp.client.stdio",
        "mcp.client.sse",
        "mcp.client.streamable_http",
        "ddgs",
        "ddgs.exceptions",
    ):
        _stub_package(pkg)

    t = sys.modules["torch"]
    t.set_num_threads = lambda *a, **kw: None
    t.device = type("_StubDevice", (), {})
    t.dtype = type("_StubDtype", (), {})
    t.Tensor = type("_StubTensor", (), {})
    t.bfloat16 = "bfloat16"
    t.float16 = "float16"
    t.float32 = "float32"
    t.int64 = "int64"

    tr = sys.modules["transformers"]
    tr.logging = types.SimpleNamespace(
        set_verbosity_info=lambda: None,
        enable_default_handler=lambda: None,
        enable_explicit_format=lambda: None,
    )
    tr.AutoTokenizer = object
    tr.PreTrainedTokenizerBase = object
    hk = sys.modules["transformers.integrations.hub_kernels"]
    hk.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: (lambda fn: fn)
    sys.modules["transformers.integrations"].hub_kernels = hk
    sys.modules["transformers.integrations"].is_kernels_available = lambda: False
    sys.modules["transformers.utils"].is_kernels_available = lambda: False
    sys.modules["openai"].AsyncOpenAI = object
    sys.modules["openai.types.chat"].ChatCompletionMessageToolCall = object
    sys.modules["pydantic"].BaseModel = type("_StubBaseModel", (), {})
    sys.modules["jinja2"].TemplateError = Exception
    rm = sys.modules["ray"]
    rm.cloudpickle = types.SimpleNamespace(dumps=lambda x: b"", loads=lambda x: None)
    rm.remote = lambda *a, **kw: (lambda fn: fn)
    rm.is_initialized = lambda: False
    sys.modules["ray.exceptions"].RayActorError = Exception
    sys.modules["ray.exceptions"].GetTimeoutError = TimeoutError
    sys.modules["mcp"].ClientSession = object
    sys.modules["mcp"].StdioServerParameters = object
    sys.modules["mcp.client.stdio"].stdio_client = object
    sys.modules["mcp.client.stdio"].get_default_environment = dict
    sys.modules["mcp.client.sse"].sse_client = object
    req = sys.modules["requests"]
    req.Response = object
    req.Session = object
    req.RequestException = Exception
    req.HTTPError = Exception
    sys.modules["requests.adapters"].HTTPAdapter = object
    sys.modules["urllib3.util.retry"].Retry = object
    sys.modules["backoff"].on_exception = lambda *a, **kw: (lambda fn: fn)
    sys.modules["backoff"].expo = object
    sys.modules["ddgs"].DDGS = object
    sys.modules["ddgs.exceptions"].DDGSException = Exception


_install_torchless_halo_stubs()

from competition.temp_alloc.halo_env import eval_orchestrator, orchestrator_dataset  # noqa: E402
from competition.temp_alloc.halo_env.environment import (  # noqa: E402
    VLM_GUESS_PROMPT,
    TemperatureAllocationEnvironment,
    build_target_vlm_prompt,
)
from competition.temp_alloc.halo_env.eval_controller import load_baseline_losses  # noqa: E402
from competition.temp_alloc.halo_env.orchestrator_env import (  # noqa: E402
    ENVIRONMENT_NAME,
    VALID_STRATEGIES,
    CountingOrchestratorEnvironment,
    build_strategy_vlm_prompt,
    extract_vlm_confidences,
    get_view_image_base64,
    parse_orchestrator_action,
    parse_vlm_response,
)
from halo.environments.episodes.episode_keys import COMPLETED_KEY, REWARD_COMPONENTS_KEY  # noqa: E402
from halo.environments.registry import build_environment, get_registered_environments  # noqa: E402


def _make_png(path: Path, color: tuple[int, int, int] = (10, 100, 200), size: int = 768) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (size, size), color=color)
    im.save(path, format="PNG")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, sha


def _fake_logprobs_choice(
    tokens: list[tuple[str, float, list[float]]], text: str, finish: str = "stop"
) -> dict[str, Any]:
    return {
        "message": {"content": text},
        "finish_reason": finish,
        "logprobs": {
            "content": [
                {
                    "token": tok,
                    "logprob": lp,
                    "top_logprobs": [{"token": tok, "logprob": top} for top in tops],
                }
                for tok, lp, tops in tokens
            ]
        },
    }


def _collect_ast_dataclass_fields(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.add(stmt.target.id)
    return names


def test_orchestrator_registration_and_yaml_schema_validity() -> None:
    """counting_orchestrator registers cleanly and YAML satisfies all Halo 1.3.0 schema & preflight constraints."""
    assert ENVIRONMENT_NAME in get_registered_environments()
    cfg_path = REPO_ROOT / "competition" / "temp_alloc" / "configs" / "async_grpo_orchestrator.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    env_kwargs = cfg["environment_kwargs"]
    sig = inspect.signature(CountingOrchestratorEnvironment.__init__)
    assert set(env_kwargs).issubset(set(sig.parameters) - {"self", "kwargs"})
    env = build_environment(cfg["environment_type"], {"max_turns": cfg["max_turns"], **env_kwargs})
    try:
        assert isinstance(env, CountingOrchestratorEnvironment)
        assert env.SHAPING_COMPONENTS == ("vlm_valid", "format_ok", "call_efficiency", "finalized")
    finally:
        env.close()

    # Preflight rules on batch math & plain sampler under isr_*
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] % cfg["num_generations"] == 0
    assert cfg["rollout_temperature"] == 1.0
    assert cfg["rollout_top_p"] == 1.0
    assert cfg["rollout_top_k"] == -1
    assert cfg["rollout_min_p"] == 0.0
    assert cfg["rollout_repetition_penalty"] == 1.0
    assert cfg["beta"] == 0.0
    assert cfg["scale_rewards"] == "group"
    assert cfg["top_entropy_quantile"] == 1.0
    assert cfg["remove_unused_columns"] is False

    halo_declared: set[str] = set()
    for rel in (
        "halo/configs/grpo_environmental.py",
        "halo/configs/script_arguments.py",
        "halo/configs/rollout_arguments.py",
        "halo/configs/grpo.py",
        "halo/configs/parallelism_arguments.py",
    ):
        halo_declared |= _collect_ast_dataclass_fields(REPO_ROOT / rel)

    trl_known = {
        "model_name_or_path",
        "attn_implementation",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "lora_task_type",
        "loss_type",
        "scale_rewards",
        "beta",
        "vllm_importance_sampling_correction",
        "top_entropy_quantile",
        "remove_unused_columns",
        "num_generations",
        "num_iterations",
        "epsilon",
        "epsilon_high",
        "num_generations_eval",
        "mask_truncated_completions",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "gradient_checkpointing_kwargs",
        "output_dir",
        "eval_strategy",
        "eval_steps",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "save_only_model",
        "logging_steps",
        "logging_first_step",
        "report_to",
        "log_completions",
        "num_completions_to_print",
    }
    unknown = set(cfg) - (halo_declared | trl_known)
    assert not unknown, f"Unrecognized keys in async_grpo_orchestrator.yaml: {sorted(unknown)}"

    train_src = (REPO_ROOT / "competition" / "temp_alloc" / "halo_env" / "train_orchestrator.py").read_text(
        encoding="utf-8"
    )
    ast.parse(train_src)
    assert "counting_orchestrator" in train_src or "register_counting_orchestrator_environment" in train_src
    assert "with_distributed_teardown" in train_src


def test_action_parsing_prompts_views_and_deepconf_polarity(tmp_path: Path) -> None:
    """Action parser, all 5 prompts, PIL grid_2x2 cache, and DeepConf positive confidence polarity work cleanly."""
    q = parse_orchestrator_action('{"action": "query", "strategy": "grid_subcount", "temperature": 0.4}', t_cap=0.8)
    assert (
        q.format_ok is True
        and q.in_range is True
        and q.strategy == "grid_subcount"
        and q.temperature == pytest.approx(0.4)
    )

    q_oor = parse_orchestrator_action('{"action": "query", "strategy": "direct", "temperature": 1.4}', t_cap=0.8)
    assert q_oor.format_ok is True and q_oor.in_range is False and q_oor.temperature == pytest.approx(0.8)

    f = parse_orchestrator_action('{"action": "finalize", "final_count": 128}', t_cap=0.8)
    assert f.format_ok is True and f.action_type == "finalize" and f.final_count == 128

    f_bad = parse_orchestrator_action('```json\n{"action": "finalize", "final_count": 42}\n```', t_cap=0.8)
    assert f_bad.format_ok is False and f_bad.action_type == "finalize" and f_bad.final_count == 42

    for st in VALID_STRATEGIES:
        view, txt, mt = build_strategy_vlm_prompt(
            strategy=st, domain="jar_3d", target_description="jelly beans", prior_valid_guesses=[80, 95]
        )
        assert txt and mt in (24, 640)
        if st == "grid_subcount":
            assert view == "grid_2x2" and "Do NOT list individual object colors" in txt
        elif st == "packing_geometry_cot":
            assert "0.64" in txt
        elif st == "verify_recount":
            assert "[80, 95]" in txt

    img_p, _ = _make_png(tmp_path / "scene.png", color=(40, 80, 120), size=64)
    b_full = get_view_image_base64(str(img_p), "full")
    b_grid = get_view_image_base64(str(img_p), "grid_2x2")
    assert b_full != b_grid
    assert get_view_image_base64(str(img_p), "grid_2x2") is b_grid

    assert (
        parse_vlm_response("FINAL_COUNT: 0", "stop", strategy="tile_zoom_4q", max_tokens=640, allow_zero=True).valid
        is True
    )
    assert (
        parse_vlm_response("FINAL_COUNT: 0", "stop", strategy="volumetric_cot", max_tokens=640, allow_zero=False).valid
        is False
    )

    # DeepConf polarity check: sharper token distribution must have HIGHER bottom10_conf and HIGHER answer_token_prob
    sharp_choice = _fake_logprobs_choice(
        [
            ("Count", -0.01, [-0.01, -12.0, -12.0]),
            ("FINAL_COUNT:", -0.01, [-0.01, -12.0, -12.0]),
            (" 42", -0.02, [-0.02, -12.0, -12.0]),
        ],
        "Count\nFINAL_COUNT: 42",
    )
    uncertain_choice = _fake_logprobs_choice(
        [
            ("Count", -1.1, [-1.1, -1.2, -1.3]),
            ("FINAL_COUNT:", -1.1, [-1.1, -1.2, -1.3]),
            (" 42", -0.9, [-0.9, -1.1, -1.4]),
        ],
        "Count\nFINAL_COUNT: 42",
    )
    sharp_m = extract_vlm_confidences(sharp_choice, parsed_count=42, valid=True)
    unc_m = extract_vlm_confidences(uncertain_choice, parsed_count=42, valid=True)
    assert sharp_m["bottom10_conf"] > unc_m["bottom10_conf"]
    assert sharp_m["self_certainty_top5"] > unc_m["self_certainty_top5"]
    assert sharp_m["answer_token_prob"] > unc_m["answer_token_prob"]


def test_orchestrator_turn1_finalize_refusal_lifecycle_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn-1 finalize refuses without terminating; 2-query episode grades synthesized count; concurrent episodes stay isolated."""
    img1, _ = _make_png(tmp_path / "a.png", color=(200, 10, 10), size=64)
    img2, _ = _make_png(tmp_path / "b.png", color=(10, 200, 10), size=64)
    b64_grid_a = get_view_image_base64(str(img1), "grid_2x2")
    b64_full_b = get_view_image_base64(str(img2), "full")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-VL-30B-A3B-Instruct"}]})
        body = json.loads(request.content.decode("utf-8"))
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        txt = body["messages"][0]["content"][1]["text"]
        ans = "100" if (b64_grid_a in url or "scene_a" in txt or "jelly" in txt) else "50"
        if b64_full_b in url:
            ans = "50"
        choice = _fake_logprobs_choice(
            [("Reason", -0.1, [-0.1, -8.0]), (f" {ans}", -0.05, [-0.05, -8.0])], f"Reason\nFINAL_COUNT: {ans}"
        )
        return httpx.Response(200, json={"choices": [choice], "usage": {"completion_tokens": 12}})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = CountingOrchestratorEnvironment(
        vlm_base_url="http://vlm.local:8001",
        vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
        t_cap=0.8,
        reward_scale=0.025,
    )
    try:

        async def run_both() -> tuple[Any, Any]:
            eids, _ = await env.reset_async(
                ["Prompt A", "Prompt B"],
                [
                    {
                        "scene_id": "a",
                        "domain": "jar_3d",
                        "target_description": "jelly beans",
                        "image_path": str(img1),
                        "fallback_count": 90.0,
                        "answer": "100",
                    },
                    {
                        "scene_id": "b",
                        "domain": "kubri_2d",
                        "target_description": "visible crabs",
                        "image_path": str(img2),
                        "fallback_count": 40.0,
                        "answer": "50",
                    },
                ],
            )
            # Episode A attempts premature finalize on Turn 1 -> refused!
            r_refuse = (await env.step_async([eids[0]], ['{"action": "finalize", "final_count": 99}']))[0]
            assert r_refuse.done is False
            assert r_refuse.info["early_finalize_refused"] is True

            # Concurrent queries on A (grid_subcount) and B (volumetric_cot)
            s_a, s_b = await env.step_async(
                eids,
                [
                    '{"action": "query", "strategy": "grid_subcount", "temperature": 0.0}',
                    '{"action": "query", "strategy": "volumetric_cot", "temperature": 0.7}',
                ],
            )
            assert s_a.done is False and s_b.done is False
            assert "[VLM Query 1/5]" in s_a.trajectory.messages[-1].content
            assert "History:" not in s_a.trajectory.messages[-1].content
            assert "[VLM Query 1/5]" in s_b.trajectory.messages[-1].content

            f_a, f_b = await env.step_async(
                eids,
                [
                    '{"action": "finalize", "final_count": 100}',
                    '{"action": "finalize", "final_count": 50}',
                ],
            )
            return f_a.trajectory, f_b.trajectory

        ta, tb = asyncio.run(run_both())
        assert ta.info[COMPLETED_KEY] is True and tb.info[COMPLETED_KEY] is True
        assert ta.info["outcome/early_finalize_refusals"] == pytest.approx(1.0)
        assert ta.info["outcome/loss_log10_sq"] == pytest.approx(0.0)
        assert tb.info["outcome/loss_log10_sq"] == pytest.approx(0.0)
        assert ta.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(1.0)
        assert ta.info[REWARD_COMPONENTS_KEY]["reward/finalized"] == pytest.approx(0.05)
        assert tb.info[REWARD_COMPONENTS_KEY]["reward/call_efficiency"] == pytest.approx(0.0)
    finally:
        env.close()


def test_unbiased_kubri_selection_and_zero_leakage_dataset_builder(tmp_path: Path) -> None:
    """Unbiased Kubri selector avoids hard-filtering skew; leakage verifier rejects cross-split collisions."""
    cands = [
        {
            "source_scene": f"train/level1/s/scene_{i:04d}",
            "shard": f"shard_{i % 4}.tar",
            "category": f"cat_{i % 7}",
            "true_count": 5 + (i * 7) % 140,
            "visible_count": 5 + (i * 7) % 140,
            "total_actual": 10 + (i * 7) % 180,
            "vis_ratio": 0.5 + 0.4 * ((i % 5) / 4.0),
            "occlusion_regime": "medium" if i % 2 else "low",
            "hard_scene": bool(i % 2),
        }
        for i in range(180)
    ]
    tr, va = orchestrator_dataset.select_occlusion_stratified_kubri_splits(cands, train_count=120, val_count=20)
    assert len(tr) == 120 and len(va) == 20
    assert {r["source_scene"] for r in tr}.isdisjoint({r["source_scene"] for r in va})

    # Verify global overlap guard
    bench_dir = tmp_path / "bench"
    k_tr = tmp_path / "kub_tr"
    k_va = tmp_path / "kub_va"
    k_te = tmp_path / "kub_te"
    k_pi = tmp_path / "kub_pi"
    g_cnt = {"i": 0}

    def mk_rows(root: Path, specs: list[tuple[str, int, str]]) -> None:
        rows = []
        for sp, n, dom in specs:
            for j in range(n):
                idx = g_cnt["i"]
                g_cnt["i"] += 1
                sid = f"{sp}_{j:03d}"
                img, sha = _make_png(root / f"images/{sid}.png", color=(idx & 255, (idx >> 8) & 255, 42), size=16)
                r = {
                    "scene_id": sid,
                    "split": sp,
                    "image_path": f"images/{sid}.png",
                    "image_sha256": sha,
                    "true_count": 20 + j * 10,
                    "visible_count": 15 + j * 8,
                    "total_actual": 25 + j * 10,
                }
                if dom == "kubri_2d":
                    r["source_scene"] = f"{sp}/level1/s_{sid}"
                    r["category"] = "duck"
                rows.append(r)
        (root / "private_scene_manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )

    mk_rows(
        bench_dir,
        [
            ("halo_train", 3, "jar_3d"),
            ("dev_val", 2, "jar_3d"),
            ("confirmatory", 2, "jar_3d"),
            ("ood_transfer", 2, "jar_3d"),
            ("dev_pilot", 2, "jar_3d"),
        ],
    )
    mk_rows(k_tr, [("kubri_train", 3, "kubri_2d")])
    mk_rows(k_va, [("kubri_dev_val", 2, "kubri_2d")])
    mk_rows(k_te, [("kubricount_transfer", 2, "kubri_2d")])
    mk_rows(k_pi, [("kubri_dev_pilot", 2, "kubri_2d")])

    out_dir = tmp_path / "out"
    res = orchestrator_dataset.build_orchestrator_datasets(
        benchmark_dir=bench_dir,
        kubri_train_dir=k_tr,
        kubri_dev_val_dir=k_va,
        kubricount_transfer_dir=k_te,
        kubri_dev_pilot_manifest=k_pi / "private_scene_manifest.jsonl",
        output_dir=out_dir,
        strict_counts=False,
    )
    assert res.overlap_report["zero_overlap"] is True
    # Fallbacks must match geometric medians of halo_train (jars) and kubri_train (kubri), ignoring test/val!
    expected_jar_fb = 10.0 ** statistics.median([math.log10(20), math.log10(30), math.log10(40)])
    assert res.domain_fallbacks["jar_3d"] == pytest.approx(expected_jar_fb)
    assert res.domain_fallbacks["kubri_2d"] == pytest.approx(expected_jar_fb)
    tr_recs = [json.loads(ln) for ln in (out_dir / "orchestrator_train.jsonl").read_text().splitlines()]
    assert [r["domain"] for r in tr_recs[:4]] == ["jar_3d", "kubri_2d", "jar_3d", "kubri_2d"]
    assert all("occlusion" not in r["prompt"].lower() for r in tr_recs)


def test_eval_orchestrator_stage_a_offsets_and_phase4_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage A 2x2 factorial + matched A/B, out-of-sample offsets, 3-seed eval, and Phase 4 compatibility pass."""
    # 1. Phase 4 backwards-compatibility check
    assert build_target_vlm_prompt(None) == VLM_GUESS_PROMPT
    assert "visible ball instances" in build_target_vlm_prompt("visible ball instances")
    assert TemperatureAllocationEnvironment(vlm_base_url="http://localhost:8001", vlm_model="m")

    # 2. Synthetic Stage A + Stage C/E mock test
    img_j, _ = _make_png(tmp_path / "jar.png", color=(50, 50, 50), size=768)
    img_k, _ = _make_png(tmp_path / "kub.png", color=(60, 60, 60), size=768)
    val_p = tmp_path / "val.jsonl"
    val_p.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {
                    "scene_id": "j1",
                    "domain": "jar_3d",
                    "answer": "100",
                    "image_path": str(img_j),
                    "fallback_count": 90.0,
                    "target_description": "jelly beans",
                    "prompt": "P1",
                },
                {
                    "scene_id": "k1",
                    "domain": "kubri_2d",
                    "answer": "40",
                    "image_path": str(img_k),
                    "fallback_count": 35.0,
                    "target_description": "visible cats",
                    "prompt": "P2",
                },
            )
        )
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ctrl.local":
            ctrl_calls["n"] += 1
            if ctrl_calls["n"] == 1:
                return httpx.Response(503, text="transient busy")
            body = json.loads(request.content.decode("utf-8"))
            n_msgs = len(body["messages"])
            reply = (
                '{"action": "query", "strategy": "volumetric_cot", "temperature": 0.0}'
                if n_msgs <= 2
                else '{"action": "finalize", "final_count": 100}'
            )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        vlm_calls["n"] += 1
        body = json.loads(request.content.decode("utf-8"))
        txt = body["messages"][0]["content"][1]["text"]
        if "nothing else" in txt:
            ans, text = "90", "90"
        elif "Only items" in txt.lower() or "center lies inside" in txt:
            ans, text = "10", "Quad\nFINAL_COUNT: 10"
        else:
            ans, text = "100", "Reason step\nFINAL_COUNT: 100"
        ch = _fake_logprobs_choice([("Step", -0.1, [-0.1, -6.0]), (f" {ans}", -0.05, [-0.05, -6.0])], text)
        return httpx.Response(200, json={"choices": [ch], "usage": {"completion_tokens": 15}})

    ctrl_calls = {"n": 0}
    vlm_calls = {"n": 0}
    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    stage_a_out = asyncio.run(
        eval_orchestrator.run_stage_a_ablation(
            dataset_path=val_p,
            vlm_url="http://vlm.local:8001",
            vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
            output_dir=tmp_path / "stage_a",
            vlm_timeout=180.0,
            fail_if_v2_below_85=True,
        )
    )
    assert stage_a_out["all_5_v2_tools_valid_ge_85pct"] is True
    assert set(stage_a_out["stage_a1_2x2_factorial"]["cells"]) == {
        "max384_minp00",
        "max384_minp05",
        "max640_minp00",
        "max640_minp05",
    }
    assert stage_a_out["stage_a2_tile_zoom_4q_at_640"]["combined"]["all4_valid_scenes"] == 2
    assert set(stage_a_out["stage_a2_v2_minus_v1"]) == {"packing_geometry_cot", "grid_subcount", "verify_recount"}
    assert (tmp_path / "stage_a" / "stage_a_phase1_draws.jsonl").is_file()
    calls_after_first = vlm_calls["n"]
    # Second run loads Pass-1 checkpoint (only 8 Pass-2 verify calls run instead of all Pass-1+Pass-2 calls)
    stage_a_resumed = asyncio.run(
        eval_orchestrator.run_stage_a_ablation(
            dataset_path=val_p,
            vlm_url="http://vlm.local:8001",
            vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
            output_dir=tmp_path / "stage_a",
            vlm_timeout=180.0,
            fail_if_v2_below_85=True,
        )
    )
    assert stage_a_resumed["total_calls"] == stage_a_out["total_calls"]
    assert vlm_calls["n"] - calls_after_first == 8

    offsets = eval_orchestrator.fit_scalar_offsets_from_episodes(
        [
            {"domain": "jar_3d", "agg_estimate": 50.0, "truth": 100.0},
            {"domain": "kubri_2d", "agg_estimate": 40.0, "truth": 40.0},
        ]
    )
    assert offsets["offsets_log10"]["jar_3d"] == pytest.approx(math.log10(2.0))
    off_p = tmp_path / "offsets.json"
    off_p.write_text(json.dumps(offsets), encoding="utf-8")

    eval_sum = asyncio.run(
        eval_orchestrator.evaluate_orchestrator(
            dataset_path=val_p,
            controller_url="http://ctrl.local:8000",
            controller_model="Qwen/Qwen3-4B-Instruct-2507",
            vlm_url="http://vlm.local:8001",
            vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
            output_dir=tmp_path / "eval_out",
            split_name="dev_val",
            seeds=(0, 1),
            run_matched_baselines=True,
            scalar_offsets_json=off_p,
            bca_resamples=500,
        )
    )
    assert eval_sum["overall"]["n_episodes"] == 4
    assert "train_scalar_debiased_5x_vol" in eval_sum["baselines"]
    assert "static_3x_vol_cot_t07" in eval_sum["paired_contrasts"]


def test_load_baseline_losses_handles_multiline_jsonl_and_json_dict(tmp_path: Path) -> None:
    jsonl_p = tmp_path / "episodes.jsonl"
    jsonl_p.write_text(
        json.dumps({"seed": 0, "scene_id": "s1", "loss_log10_sq": 0.04})
        + "\n"
        + json.dumps({"seed": 1, "scene_id": "s1", "loss_log10_sq": 0.09})
        + "\n",
        encoding="utf-8",
    )
    parsed = load_baseline_losses(jsonl_p)
    assert parsed == {(0, "s1"): pytest.approx(0.04), (1, "s1"): pytest.approx(0.09)}

    dict_p = tmp_path / "losses.json"
    dict_p.write_text(json.dumps({"s1": 0.05, "s2": 0.12}), encoding="utf-8")
    assert load_baseline_losses(dict_p) == {(None, "s1"): pytest.approx(0.05), (None, "s2"): pytest.approx(0.12)}
