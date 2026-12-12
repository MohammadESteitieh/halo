"""Unit and integration tests for the Halo Async-GRPO temperature-allocation kit."""

import ast
import asyncio
import base64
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
    """Install minimal stubs for heavy GPU dependencies when running CPU tests outside Halo Docker."""
    if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
        return

    packages = (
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
    )
    for pkg in packages:
        _stub_package(pkg)

    torch_mod = sys.modules["torch"]
    torch_mod.set_num_threads = lambda *a, **kw: None
    torch_mod.device = type("_StubDevice", (), {})
    torch_mod.dtype = type("_StubDtype", (), {})
    torch_mod.Tensor = type("_StubTensor", (), {})
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.int64 = "int64"

    tr_mod = sys.modules["transformers"]
    tr_mod.logging = types.SimpleNamespace(
        set_verbosity_info=lambda: None,
        enable_default_handler=lambda: None,
        enable_explicit_format=lambda: None,
    )
    tr_mod.AutoTokenizer = object
    tr_mod.PreTrainedTokenizerBase = object

    hk = sys.modules["transformers.integrations.hub_kernels"]
    hk.use_kernel_func_from_hub_with_fallback = lambda *a, **kw: (lambda fn: fn)
    sys.modules["transformers.integrations"].hub_kernels = hk
    sys.modules["transformers.integrations"].is_kernels_available = lambda: False
    sys.modules["transformers.utils"].is_kernels_available = lambda: False

    sys.modules["openai"].AsyncOpenAI = object
    sys.modules["openai.types.chat"].ChatCompletionMessageToolCall = object

    class _StubBaseModel:
        pass

    sys.modules["pydantic"].BaseModel = _StubBaseModel
    sys.modules["jinja2"].TemplateError = Exception

    ray_mod = sys.modules["ray"]
    ray_mod.cloudpickle = types.SimpleNamespace(dumps=lambda x: b"", loads=lambda x: None)
    ray_mod.remote = lambda *a, **kw: (lambda fn: fn)
    ray_mod.is_initialized = lambda: False
    sys.modules["ray.exceptions"].RayActorError = Exception
    sys.modules["ray.exceptions"].GetTimeoutError = TimeoutError

    sys.modules["mcp"].ClientSession = object
    sys.modules["mcp"].StdioServerParameters = object
    sys.modules["mcp.client.stdio"].stdio_client = object
    sys.modules["mcp.client.stdio"].get_default_environment = dict
    sys.modules["mcp.client.sse"].sse_client = object

    req_mod = sys.modules["requests"]
    req_mod.Response = object
    req_mod.Session = object
    req_mod.RequestException = Exception
    req_mod.HTTPError = Exception
    sys.modules["requests.adapters"].HTTPAdapter = object
    sys.modules["urllib3.util.retry"].Retry = object
    sys.modules["backoff"].on_exception = lambda *a, **kw: (lambda fn: fn)
    sys.modules["backoff"].expo = object
    sys.modules["ddgs"].DDGS = object
    sys.modules["ddgs.exceptions"].DDGSException = Exception


_install_torchless_halo_stubs()

from competition.temp_alloc.halo_env import dataset_builder, eval_controller  # noqa: E402
from competition.temp_alloc.halo_env.environment import (  # noqa: E402
    ENVIRONMENT_NAME,
    VLM_GUESS_PROMPT,
    VLM_MAX_TOKENS,
    TemperatureAllocationEnvironment,
    compute_swarm_aggregate,
    compute_vlm_seed,
    parse_temperature_action,
    parse_vlm_guess,
)
from halo.environments.episodes.episode_keys import (  # noqa: E402
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    REWARD_COMPONENTS_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: E402
from halo.environments.registry import build_environment, get_registered_environments  # noqa: E402


def _make_dummy_png(path: Path, color: tuple[int, int, int] = (120, 40, 200)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), color=color)
    img.save(path, format="PNG")
    return path


def test_registry_and_constructor_validation() -> None:
    """Environment registers under 'temperature_allocation' and validates kwargs strictly."""
    assert ENVIRONMENT_NAME in get_registered_environments()
    env = build_environment(
        "temperature_allocation",
        {
            "vlm_base_url": "http://localhost:8001",
            "vlm_model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "t_cap": 1.3,
        },
    )
    try:
        assert isinstance(env, TemperatureAllocationEnvironment)
        assert env.max_turns == 5
        assert env.requires_answer is True
        assert env.vlm_base_url == "http://localhost:8001/v1"
        assert env.SHAPING_COMPONENTS == ("valid_frac", "format_ok", "invalid_temps")
    finally:
        env.close()

    with pytest.raises(TypeError, match="unexpected_typo"):
        build_environment(
            "temperature_allocation",
            {
                "vlm_base_url": "http://localhost:8001/v1",
                "vlm_model": "m",
                "unexpected_typo": 123,
            },
        )

    with pytest.raises(ValueError, match="t_cap"):
        TemperatureAllocationEnvironment(vlm_base_url="http://localhost:8001", vlm_model="m", t_cap=0.0)


def test_pure_parsing_and_aggregation_helpers() -> None:
    """Controller action parsing, VLM strict integer parsing, and log10-median aggregation match spec."""
    ok = parse_temperature_action('  {"temperature": 0.75}  ', t_cap=1.3)
    assert ok.format_ok is True
    assert ok.in_range is True
    assert ok.temperature == pytest.approx(0.75)

    out_of_range = parse_temperature_action('{"temperature": 2.4}', t_cap=1.3)
    assert out_of_range.format_ok is True
    assert out_of_range.in_range is False
    assert out_of_range.temperature == pytest.approx(1.3)

    neg = parse_temperature_action('{"temperature": -0.5}', t_cap=1.3)
    assert neg.format_ok is True
    assert neg.in_range is False
    assert neg.temperature == pytest.approx(0.0)

    bare = parse_temperature_action("0.45", t_cap=1.3)
    assert bare.format_ok is False
    assert bare.in_range is True
    assert bare.temperature == pytest.approx(0.45)

    embedded = parse_temperature_action('```json\n{"temperature": 0.9}\n```', t_cap=1.3)
    assert embedded.format_ok is False
    assert embedded.in_range is True
    assert embedded.temperature == pytest.approx(0.9)

    bool_json = parse_temperature_action('{"temperature": true}', t_cap=1.3)
    assert bool_json.format_ok is False
    assert bool_json.in_range is False

    bad = parse_temperature_action("pick medium temperature please", t_cap=1.3)
    assert bad.format_ok is False
    assert bad.in_range is False

    assert parse_vlm_guess(" 142\n", "stop").guess == 142
    assert parse_vlm_guess("142", "stop").valid is True
    assert parse_vlm_guess("142", "length").valid is False
    assert parse_vlm_guess("142", "stop", completion_tokens=VLM_MAX_TOKENS).valid is False
    assert parse_vlm_guess("0", "stop").valid is False
    assert parse_vlm_guess("120 beans", "stop").valid is False
    assert parse_vlm_guess("\u0661\u0662\u0663", "stop").valid is False

    assert compute_swarm_aggregate([80, 100, 120, 140, 200], fallback_count=95.0) == pytest.approx(120.0)
    assert compute_swarm_aggregate([80, 100, 144, 200], fallback_count=95.0) == pytest.approx(120.0)
    assert compute_swarm_aggregate([80, 100, 144], fallback_count=95.0) == pytest.approx(100.0)
    assert compute_swarm_aggregate([80, 100], fallback_count=95.0) == pytest.approx(95.0)
    assert compute_swarm_aggregate([], fallback_count=95.0) == pytest.approx(95.0)

    seed = compute_vlm_seed("confirmatory", "jar_01", "arm_0", 0.7, 1)
    assert 0 <= seed < (1 << 31)
    assert seed == compute_vlm_seed("confirmatory", "jar_01", "arm_0", 0.7, 1)


def test_full_episode_lifecycle_and_payload_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full 5-turn async episode sends exact VLM payload and computes expected grade and rollout metrics."""
    png_path = _make_dummy_png(tmp_path / "jar.png")
    expected_b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    captured_requests: list[dict[str, Any]] = []
    vlm_guesses = ["95", "105", "100", "110", "90"]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-VL-30B-A3B-Instruct"}]})
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        idx = len(captured_requests) - 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": vlm_guesses[idx]}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 3},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Client(transport=transport).get(url, **kw))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = TemperatureAllocationEnvironment(
        vlm_base_url="http://vlm.local:8001",
        vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
        t_cap=1.3,
        reward_scale=0.08,
    )
    try:
        env.verify_backend()

        async def run_episode() -> tuple[Any, dict[str, float]]:
            eids, steps = await env.reset_async(
                ["Prompt for turn 1"],
                [
                    {
                        "scene_id": "jar_001",
                        "image_path": str(png_path),
                        "fallback_count": 80.0,
                        "answer": "100",
                        "seed": 7,
                        "split": "confirmatory",
                    }
                ],
            )
            eid = eids[0]
            step = steps[0]
            assert len(step.observation) == 2
            assert step.observation[0]["role"] == "system"
            assert step.observation[1]["role"] == "user"

            temps = [0.0, 0.3, 0.7, 1.0, 1.2]
            for turn_idx, temp in enumerate(temps, start=1):
                step = (await env.step_async([eid], [json.dumps({"temperature": temp})]))[0]
                if turn_idx < 5:
                    assert step.done is False
                    last_user = step.trajectory.messages[-1].content
                    assert f"[Turn {turn_idx}/5]" in last_user
                    assert f"Remaining turns: {5 - turn_idx}" in last_user
                else:
                    assert step.done is True
                    assert step.truncated is False

            metrics = env.rollout_metrics(step.trajectory)
            return step, metrics

        final_step, metrics = asyncio.run(run_episode())
        traj = final_step.trajectory
        assert traj.info[COMPLETED_KEY] is True
        assert traj.info["agg_estimate"] == pytest.approx(100.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(1.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/valid_frac"] == pytest.approx(1.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/format_ok"] == pytest.approx(1.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/invalid_temps"] == pytest.approx(0.0)
        assert metrics["outcome/loss_log10_sq"] == pytest.approx(0.0)
        assert metrics["outcome/mae_beans"] == pytest.approx(0.0)
        assert metrics["outcome/used_fallback"] == pytest.approx(0.0)
        assert metrics["outcome/mean_temperature"] == pytest.approx(statistics.fmean([0.0, 0.3, 0.7, 1.0, 1.2]))
        assert metrics["outcome/vlm_tokens"] == pytest.approx(15.0)
        assert "_episode_nonce" not in traj.info
        assert "answer" not in traj.info["context"]

        assert len(captured_requests) == 5
        req0 = captured_requests[0]
        assert req0["model"] == "Qwen/Qwen3-VL-30B-A3B-Instruct"
        assert req0["top_p"] == 1.0
        assert req0["max_tokens"] == 24
        assert req0["top_k"] == -1
        assert req0["min_p"] == 0.0
        assert req0["repetition_penalty"] == 1.0
        assert req0["presence_penalty"] == 0.0
        assert req0["frequency_penalty"] == 0.0
        assert req0["messages"][0]["content"][0]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"
        assert req0["messages"][0]["content"][1]["text"] == VLM_GUESS_PROMPT
    finally:
        env.close()


def test_fallback_shaping_and_turn_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fallback triggers on <3 valid VLM guesses; shaping penalizes bad format/range; cut/empty turns recover."""
    png_path = _make_dummy_png(tmp_path / "jar2.png")
    vlm_replies = [
        ("100", "stop"),
        ("about 120 beans", "stop"),
        ("150", "length"),
        ("200", "stop"),
        ("0", "stop"),
    ]
    call_idx = {"i": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        text, reason = vlm_replies[call_idx["i"]]
        call_idx["i"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": reason}],
                "usage": {"completion_tokens": 4},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = TemperatureAllocationEnvironment(
        vlm_base_url="http://vlm.local:8001/v1",
        vlm_model="vlm",
        t_cap=1.3,
        reward_scale=0.08,
    )
    try:

        async def run() -> Any:
            eids, _ = await env.reset_async(
                ["Turn 1"],
                [{"scene_id": "s2", "image_path": str(png_path), "fallback_count": 100.0, "answer": "200"}],
            )
            eid = eids[0]
            actions = [
                '{"temperature": 0.5}',
                "0.7",
                '{"temperature": 1.8}',
                '{"temperature": 0.9}',
                '{"temperature": 1.0}',
            ]
            step = None
            for act in actions:
                step = (await env.step_async([eid], [act]))[0]
            return step

        final_step = asyncio.run(run())
        traj = final_step.trajectory
        expected_loss = (math.log10(100.0 / 200.0)) ** 2
        expected_obj = math.exp(-expected_loss / 0.08)
        assert traj.info["agg_estimate"] == pytest.approx(100.0)
        assert traj.info["outcome/used_fallback"] == pytest.approx(1.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/objective"] == pytest.approx(expected_obj)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/valid_frac"] == pytest.approx(2.0 / 5.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/format_ok"] == pytest.approx(4.0 / 5.0)
        assert traj.info[REWARD_COMPONENTS_KEY]["reward/invalid_temps"] == pytest.approx(-0.05)

        async def run_recovery() -> tuple[Any, Any]:
            eids, _ = await env.reset_async(
                ["Turn 1"],
                [{"scene_id": "s3", "image_path": str(png_path), "fallback_count": 100.0, "answer": "100"}],
            )
            eid = eids[0]
            cut_step = (await env.step_async([eid], ['{"temperature": 0.'], [{"finish_reason": "length"}]))[0]
            empty_step = (await env.step_async([eid], ["   "], [{"finish_reason": "stop"}]))[0]
            return cut_step, empty_step

        cut_step, empty_step = asyncio.run(run_recovery())
        assert cut_step.done is False
        assert cut_step.info["length_cutoff"] is True
        assert empty_step.done is False
        assert empty_step.info["empty"] is True
        assert call_idx["i"] == 5
    finally:
        env.close()


def test_vlm_outage_marks_episode_invalid_after_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Persistent VLM 5xx / connection errors retry bounded times and mark EPISODE_INVALID_KEY."""
    png_path = _make_dummy_png(tmp_path / "jar_outage.png")
    attempts = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        return httpx.Response(503, text="service unavailable")

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = TemperatureAllocationEnvironment(
        vlm_base_url="http://vlm.local:8001/v1",
        vlm_model="vlm",
        vlm_max_retries=2,
        vlm_retry_backoff=0.0,
    )
    try:

        async def run() -> Any:
            eids, _ = await env.reset_async(
                ["Turn 1"],
                [{"scene_id": "outage_1", "image_path": str(png_path), "fallback_count": 90.0, "answer": "100"}],
            )
            return (await env.step_async([eids[0]], ['{"temperature": 0.5}']))[0]

        step = asyncio.run(run())
        assert attempts["count"] == 3
        assert step.done is True
        assert step.trajectory.episode_invalid is True
        assert step.trajectory.info[EPISODE_INVALID_KEY] is True
        assert "503" in step.trajectory.info[EPISODE_INVALID_REASON_KEY]
        assert step.trajectory.total_reward == pytest.approx(0.0)
        assert step.trajectory.info[REWARD_COMPONENTS_KEY] == {
            "reward/turn_shaping": 0.0,
            "reward/valid_frac": 0.0,
            "reward/format_ok": 0.0,
            "reward/invalid_temps": 0.0,
            "reward/objective": 0.0,
        }
        grade = env._grade_episode(step.trajectory)
        assert grade == EpisodeGrade(
            objective=0.0, shaping={"valid_frac": 0.0, "format_ok": 0.0, "invalid_temps": 0.0}
        )
    finally:
        env.close()


def test_concurrent_episodes_stay_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent episodes on a single environment instance never leak state across trajectories."""
    png_a = _make_dummy_png(tmp_path / "a.png", color=(255, 0, 0))
    png_b = _make_dummy_png(tmp_path / "b.png", color=(0, 255, 0))
    b64_a = base64.b64encode(png_a.read_bytes()).decode("ascii")
    b64_b = base64.b64encode(png_b.read_bytes()).decode("ascii")

    async def async_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        if b64_a in url:
            await asyncio.sleep(0.01)
            guess = "50"
        elif b64_b in url:
            await asyncio.sleep(0.002)
            guess = "250"
        else:
            raise AssertionError("Unexpected image payload")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": guess}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2},
            },
        )

    transport = httpx.MockTransport(async_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = TemperatureAllocationEnvironment(vlm_base_url="http://vlm.local:8001/v1", vlm_model="vlm")

    async def play_one(scene_id: str, image_path: Path, truth: str, temp: float) -> Any:
        eids, _ = await env.reset_async(
            [f"Scene {scene_id}"],
            [{"scene_id": scene_id, "image_path": str(image_path), "fallback_count": 100.0, "answer": truth}],
        )
        eid = eids[0]
        step = None
        for _ in range(5):
            step = (await env.step_async([eid], [json.dumps({"temperature": temp})]))[0]
        return step.trajectory

    async def run_all() -> tuple[Any, Any]:
        return await asyncio.gather(
            play_one("scene_a", png_a, "50", 0.2),
            play_one("scene_b", png_b, "250", 0.9),
        )

    try:
        traj_a, traj_b = asyncio.run(run_all())
        assert traj_a.info["guesses"] == [50, 50, 50, 50, 50]
        assert traj_b.info["guesses"] == [250, 250, 250, 250, 250]
        assert traj_a.info["temperatures"] == [0.2] * 5
        assert traj_b.info["temperatures"] == [0.9] * 5
        assert traj_a.info["agg_estimate"] == pytest.approx(50.0)
        assert traj_b.info["agg_estimate"] == pytest.approx(250.0)
    finally:
        env.close()


def test_dataset_builder_zero_overlap_and_image_exclusion(tmp_path: Path) -> None:
    """Dataset builder creates text-only JSONLs, rewrites image paths, and rejects split leakage."""
    manifest_rows = [
        {
            "scene_id": "pilot_1",
            "split": "dev_pilot",
            "true_count": 40,
            "image_path": "/local/bench/p1.png",
            "image_sha256": "h_p1",
        },
        {
            "scene_id": "pilot_2",
            "split": "dev_pilot",
            "true_count": 160,
            "image_path": "/local/bench/p2.png",
            "image_sha256": "h_p2",
        },
        {
            "scene_id": "tr_1",
            "split": "halo_train",
            "true_count": 55,
            "image_path": "/local/bench/train/tr1.png",
            "image_sha256": "h_tr1",
        },
        {
            "scene_id": "tr_2",
            "split": "halo_train",
            "true_count": 110,
            "image_path": "/local/bench/train/tr2.png",
            "image_sha256": "h_tr2",
        },
        {
            "scene_id": "dv_1",
            "split": "dev_val",
            "true_count": 75,
            "image_path": "/local/bench/val/dv1.png",
            "image_sha256": "h_dv1",
        },
        {
            "scene_id": "cf_1",
            "split": "confirmatory",
            "true_count": 210,
            "image_path": "/local/bench/conf/cf1.png",
            "image_sha256": "h_cf1",
        },
    ]
    manifest_path = tmp_path / "private_scene_manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "hf_jsonl"
    summary = dataset_builder.build_halo_datasets(
        manifest_path=manifest_path,
        output_dir=out_dir,
        t_cap=1.3,
        source_image_root="/local/bench",
        target_image_root="/outputs/benchmark",
    )
    assert summary.fallback_count == pytest.approx(80.0)
    assert summary.split_counts == {"halo_train": 2, "dev_val": 1, "confirmatory": 1}

    for split_name in ("halo_train", "dev_val", "confirmatory"):
        rows = [
            json.loads(line) for line in (out_dir / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        for row in rows:
            assert set(row) == {"prompt", "answer", "scene_id", "image_path", "fallback_count"}
            assert not (set(row) & dataset_builder.FORBIDDEN_IMAGE_COLUMNS)
            assert isinstance(row["answer"], str)
            assert row["image_path"].startswith("/outputs/benchmark/")
            assert "max T=1.3" in row["prompt"]

    leak_scene_manifest = tmp_path / "leak_scene.jsonl"
    leak_rows = [
        *manifest_rows,
        {
            "scene_id": "tr_1",
            "split": "confirmatory",
            "true_count": 99,
            "image_path": "/local/bench/x.png",
            "image_sha256": "h_x",
        },
    ]
    leak_scene_manifest.write_text("\n".join(json.dumps(r) for r in leak_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="scene_id"):
        dataset_builder.build_halo_datasets(leak_scene_manifest, tmp_path / "out_leak1")

    leak_sha_manifest = tmp_path / "leak_sha.jsonl"
    leak_sha_rows = [
        *manifest_rows,
        {
            "scene_id": "cf_2",
            "split": "confirmatory",
            "true_count": 99,
            "image_path": "/local/bench/x.png",
            "image_sha256": "h_tr1",
        },
    ]
    leak_sha_manifest.write_text("\n".join(json.dumps(r) for r in leak_sha_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="image_sha256"):
        dataset_builder.build_halo_datasets(leak_sha_manifest, tmp_path / "out_leak2")


def test_eval_controller_3_seed_and_bca_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standalone evaluator runs 3 seeds, logs turn sequences, and computes BCa paired contrasts."""
    img1 = _make_dummy_png(tmp_path / "c1.png", color=(10, 20, 30))
    img2 = _make_dummy_png(tmp_path / "c2.png", color=(40, 50, 60))
    ds_path = tmp_path / "confirmatory.jsonl"
    ds_rows = [
        {"prompt": "Turn 1 c1", "answer": "100", "scene_id": "c1", "image_path": str(img1), "fallback_count": 100.0},
        {"prompt": "Turn 1 c2", "answer": "200", "scene_id": "c2", "image_path": str(img2), "fallback_count": 100.0},
    ]
    ds_path.write_text("\n".join(json.dumps(r) for r in ds_rows) + "\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.host == "ctrl.local":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"temperature": 0.4}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 6},
                },
            )
        if request.url.host == "vlm.local":
            temp = body["temperature"]
            # Controller uses T=0.4 -> accurate; static baseline uses T=0.0 -> biased away from truth.
            guess = "100" if abs(temp - 0.4) < 1e-6 else "50"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": guess}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 2},
                },
            )
        raise AssertionError(f"Unexpected host {request.url.host}")

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    eval_out = tmp_path / "eval_out"
    summary = asyncio.run(
        eval_controller.evaluate_controller(
            dataset_path=ds_path,
            controller_url="http://ctrl.local:8000",
            controller_model="Qwen/Qwen3-4B-Instruct-2507",
            vlm_url="http://vlm.local:8001",
            vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
            output_dir=eval_out,
            seeds=(0, 1, 2),
            static_baselines={"five_greedy": (0.0, 0.0, 0.0, 0.0, 0.0)},
        )
    )
    assert summary["seeds"] == [0, 1, 2]
    assert summary["overall"]["n_episodes"] == 6
    assert summary["overall"]["mean_controller_completion_tokens"] == pytest.approx(30.0)
    contrast = summary["paired_contrasts"]["five_greedy"]["whole_scene_mean"]
    assert contrast["mean_diff"] < 0.0
    assert (eval_out / "episodes.jsonl").is_file()
    assert (eval_out / "summary.json").is_file()

    bca = eval_controller.paired_bca_bootstrap(
        [0.01, 0.02, 0.015, 0.03, 0.01, 0.02],
        [0.08, 0.09, 0.07, 0.11, 0.06, 0.10],
        n_resamples=2000,
        seed=42,
    )
    assert bca["mean_diff"] < 0.0
    assert bca["bca_ci_low"] <= bca["mean_diff"] <= bca["bca_ci_high"] < 0.0
    assert 0.0 <= bca["wilcoxon_p"] <= 1.0


def _collect_ast_dataclass_fields(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.add(stmt.target.id)
    return names


def test_yaml_config_keys_and_env_kwargs_match_halo_schema() -> None:
    """Every key in async_grpo_temp_controller.yaml is valid for Halo Environmental GRPO and our env."""
    cfg_path = REPO_ROOT / "competition" / "temp_alloc" / "configs" / "async_grpo_temp_controller.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    env_kwargs = cfg["environment_kwargs"]
    sig = inspect.signature(TemperatureAllocationEnvironment.__init__)
    assert set(env_kwargs).issubset(set(sig.parameters) - {"self", "kwargs"})

    env = build_environment(cfg["environment_type"], {"max_turns": cfg["max_turns"], **env_kwargs})
    env.close()

    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] % cfg["num_generations"] == 0
    assert cfg["per_device_eval_batch_size"] % cfg["num_generations_eval"] == 0
    assert "system_prompt" not in cfg
    assert "max_completion_length" not in cfg
    assert "text_only_model" not in cfg

    halo_declared: set[str] = set()
    for rel in (
        "halo/configs/grpo_environmental.py",
        "halo/configs/script_arguments.py",
        "halo/configs/rollout_arguments.py",
        "halo/configs/grpo.py",
        "halo/configs/parallelism_arguments.py",
    ):
        halo_declared |= _collect_ast_dataclass_fields(REPO_ROOT / rel)

    # TRL GRPOConfig / TrainingArguments / ModelConfig fields used in the YAML.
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
        "num_generations",
        "num_iterations",
        "epsilon",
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
    assert not unknown, f"Unrecognized keys in YAML config: {sorted(unknown)}"

    train_src = (REPO_ROOT / "competition" / "temp_alloc" / "halo_env" / "train_controller.py").read_text(
        encoding="utf-8"
    )
    ast.parse(train_src)
    assert "with_distributed_teardown" in train_src
    assert "scripts.training.grpo.environmental" in train_src


def test_verify_backend_and_missing_context_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """verify_backend checks served VLM model id and reset/grade fail cleanly on missing context."""
    png_path = _make_dummy_png(tmp_path / "guard.png")
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"data": [{"id": "some-other-model"}]}))
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Client(transport=transport).get(url, **kw))

    env = TemperatureAllocationEnvironment(
        vlm_base_url="http://vlm.local:8001/v1",
        vlm_model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    try:
        with pytest.raises(ValueError, match="Qwen/Qwen3-VL-30B-A3B-Instruct"):
            env.verify_backend()

        with pytest.raises(ValueError, match="image_path"):
            asyncio.run(env.reset_async(["p"], [{"scene_id": "x", "fallback_count": 100.0}]))

        with pytest.raises(ValueError, match="fallback_count"):
            asyncio.run(env.reset_async(["p"], [{"scene_id": "x", "image_path": str(png_path)}]))

        async def run_null_answer() -> Any:
            eids, _ = await env.reset_async(
                ["p"],
                [{"scene_id": "x", "image_path": str(png_path), "fallback_count": 100.0, "answer": None}],
            )
            return env.finalize_truncated(eids)[0]

        step = asyncio.run(run_null_answer())
        assert step.trajectory.episode_invalid is True
    finally:
        env.close()


def test_eval_controller_unproductive_turn_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn-record merging stays aligned across an empty first controller turn."""
    img = _make_dummy_png(tmp_path / "u1.png")
    ds_path = tmp_path / "u.jsonl"
    ds_path.write_text(
        json.dumps(
            {"prompt": "T1", "answer": "100", "scene_id": "u1", "image_path": str(img), "fallback_count": 100.0}
        )
        + "\n",
        encoding="utf-8",
    )
    ctrl_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ctrl.local":
            ctrl_calls["n"] += 1
            text = "" if ctrl_calls["n"] == 1 else '{"temperature": 0.5}'
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "100"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    out_dir = tmp_path / "eval_unprod"
    asyncio.run(
        eval_controller.evaluate_controller(
            dataset_path=ds_path,
            controller_url="http://ctrl.local:8000",
            controller_model="ctrl",
            vlm_url="http://vlm.local:8001",
            vlm_model="vlm",
            output_dir=out_dir,
            seeds=(0,),
        )
    )
    rec = json.loads((out_dir / "episodes.jsonl").read_text(encoding="utf-8").strip())
    assert len(rec["turns"]) == 5
    assert rec["turns"][0].get("unproductive_turn") is True
    assert rec["turns"][1]["vlm_guess"] == 100
    assert rec["temperatures"] == [0.5, 0.5, 0.5, 0.5]


def test_vlm_disable_thinking_and_eval_holm_p(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vlm_disable_thinking injects chat_template_kwargs and eval_controller computes holm_p."""
    img = _make_dummy_png(tmp_path / "g4.png")
    ds_path = tmp_path / "g4.jsonl"
    ds_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "prompt": "T1",
                        "answer": "100",
                        "scene_id": "g1",
                        "image_path": str(img),
                        "fallback_count": 100.0,
                    }
                ),
                json.dumps(
                    {
                        "prompt": "T1",
                        "answer": "120",
                        "scene_id": "g2",
                        "image_path": str(img),
                        "fallback_count": 100.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    seen_vlm_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.host == "ctrl.local":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"temperature": 0.4}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        seen_vlm_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "100"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_async_client(transport=transport, **kw))

    env = TemperatureAllocationEnvironment(
        vlm_base_url="http://vlm.local:8001",
        vlm_model="google/gemma-4-26B-A4B-it",
        vlm_disable_thinking=True,
    )
    try:

        async def _step_once() -> None:
            eids, _ = await env.reset_async(
                ["T1"],
                [{"scene_id": "g1", "image_path": str(img), "fallback_count": 100.0, "answer": "100"}],
            )
            steps = await env.step_async(eids, ['{"temperature": 0.4}'])
            assert len(steps) == 1
            assert seen_vlm_payloads[-1]["chat_template_kwargs"] == {"enable_thinking": False}

        asyncio.run(_step_once())
    finally:
        env.close()

    summary = asyncio.run(
        eval_controller.evaluate_controller(
            dataset_path=ds_path,
            controller_url="http://ctrl.local:8000",
            controller_model="ctrl",
            vlm_url="http://vlm.local:8001",
            vlm_model="vlm",
            output_dir=tmp_path / "holm_out",
            seeds=(0,),
            static_baselines={"base_a": (0.0,), "base_b": (0.2,)},
        )
    )
    assert "holm_p" in summary["paired_contrasts"]["base_a"]["whole_scene_mean"]
    assert "holm_p" in summary["paired_contrasts"]["base_b"]["whole_scene_mean"]
