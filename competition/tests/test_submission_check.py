"""Offline submission checks reject incomplete inputs without launching evaluation."""

import copy
import subprocess
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from competition.check_submission import check_submission, main

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def submission(tmp_path):
    yaml = YAML(typ="safe")
    template = yaml.load((REPO_ROOT / "competition/submission.yaml").read_text())
    template["extra"] = {}
    template["run"]["minutes"] = None
    for key in ("baseline", "value", "repeats", "seed"):
        template["result"][key] = None
    manifest = copy.deepcopy(template)
    manifest.update(
        track="ft-hf",
        title="Test controller",
        description="Test fixture only",
        base_commit="a" * 40,
        final_review=True,
        writeup="https://huggingface.co/spaces/team/writeup",
        artifacts=["results.txt"],
        agents=[{"name": "test", "model": "test"}],
        extra={"model": "team/base"},
    )
    manifest["run"].update(gpus=1, hardware="H100", minutes=2.0, config="config.yaml")
    manifest["result"].update(
        metric="error", unit="score", baseline=1.0, value=0.9, repeats=3, seed=0, conditions="fixture"
    )
    manifest["finetune"].update(
        checkpoint="team/controller",
        dataset="https://huggingface.co/datasets/team/train",
        eval_data="team/eval",
        post="https://x.com/team/status/123",
        recipe="config.yaml",
        dataset_code="data.py",
        command="python train.py",
    )
    command = (
        "python3 -m competition.temp_alloc.halo_env.eval_controller --dataset eval.jsonl "
        "--controller-url http://localhost:8000/v1 --controller-model team/base "
        "--vlm-url http://localhost:8001/v1 --vlm-model team/vlm "
        f"--output-dir {tmp_path.parent / 'eval-output'}"
    )
    manifest["run"]["command"] = command
    manifest["finetune"]["eval_command"] = command
    for name in ("config.yaml", "data.py", "results.txt", "eval.jsonl", "competition/SUBMISSION.md"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test fixture\n")
    for evaluator_name in (
        "competition/temp_alloc/halo_env/eval_controller.py",
        "competition/temp_alloc/halo_env/eval_orchestrator.py",
    ):
        evaluator = Path(evaluator_name)
        (tmp_path / evaluator).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / evaluator).write_text((REPO_ROOT / evaluator).read_text())
    tracked = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()}
    return manifest, template, tmp_path, tracked


def test_complete_fixture_accepts_zero_seed_and_omitted_default_eval_seeds(submission):
    assert check_submission(*submission) == []


def test_pending_submission_lists_all_missing_deliverables(submission):
    manifest, *_ = submission
    manifest["final_review"] = False
    manifest["result"]["baseline"] = None
    manifest["result"]["value"] = None
    manifest["finetune"]["checkpoint"] = ""
    manifest["finetune"]["dataset"] = ""
    manifest["finetune"]["eval_data"] = ""
    manifest["writeup"] = ""
    manifest["finetune"]["post"] = ""
    fields = {error.split(":", 1)[0] for error in check_submission(*submission)}
    assert fields == {
        "final_review",
        "result.baseline",
        "result.value",
        "finetune.checkpoint",
        "finetune.dataset",
        "finetune.eval_data",
        "writeup",
        "finetune.post",
    }


def test_schema_rejects_unknown_missing_and_wrong_type_fields(submission, subtests):
    for path, value, expected in (
        (("run", "gpus"), True, "expected int"),
        (("run", "gpus"), "2", "expected int"),
        (("run",), [], "expected a mapping"),
        (("extra",), {"model": 123}, "must be strings"),
        (("unexpected",), "x", "unknown key"),
    ):
        with subtests.test(path=path, value=value):
            case = copy.deepcopy(submission[0])
            parent = case if len(path) == 1 else case[path[0]]
            parent[path[-1]] = value
            assert any(expected in error for error in check_submission(case, *submission[1:]))
    del submission[0]["finetune"]["recipe"]
    assert "manifest.finetune.recipe: missing key" in check_submission(*submission)


def test_measurements_reject_nonfinite_boolean_and_quoted_numbers(submission, subtests):
    for value in (True, "0.9", float("nan"), float("inf"), None, 10**400):
        with subtests.test(value=value):
            submission[0]["result"]["value"] = value
            assert "result.value: missing finite numeric measurement" in check_submission(*submission)


def test_missing_eval_arguments_fail_in_both_commands(submission):
    for section, key in (("run", "command"), ("finetune", "eval_command")):
        submission[0][section][key] = submission[0][section][key].replace("--vlm-url http://localhost:8001/v1 ", "")
    errors = check_submission(*submission)
    assert len(errors) == 2
    assert all("--vlm-url" in error and "required" in error for error in errors)


def test_eval_rejects_missing_values_unknown_options_and_bad_seeds(submission, subtests):
    command = submission[0]["run"]["command"]
    for suffix in (" --seeds 0 0 1", " --seeds bad", " --bogus option", " --controller-url"):
        with subtests.test(suffix=suffix):
            submission[0]["run"]["command"] = command + suffix
            assert any(error.startswith("run.command:") for error in check_submission(*submission))


def test_eval_accepts_equals_flags_and_distinct_explicit_seeds(submission):
    submission[0]["run"]["command"] = (
        submission[0]["run"]["command"].replace("--controller-model team/base", "--controller-model=team/base")
        + " --seeds 0 1 2"
    )
    assert check_submission(*submission) == []


def test_eval_missing_data_and_output_in_repo_are_reported(submission):
    manifest, _, root, _ = submission
    (root / "eval.jsonl").unlink()
    manifest["run"]["command"] = manifest["run"]["command"].split("--output-dir")[0] + "--output-dir results"
    errors = check_submission(*submission)
    assert any("runtime prerequisite" in error for error in errors)
    assert any("outside the repository" in error for error in errors)


def test_manifest_command_is_never_executed(submission):
    marker = submission[2] / "should-not-exist"
    submission[0]["run"]["command"] = f"touch {marker}"
    assert any("direct Python" in error for error in check_submission(*submission))
    assert not marker.exists()


def test_artifacts_must_exist_be_tracked_and_fit_limit(submission, subtests):
    manifest, _, root, tracked = submission
    cases = ("missing.txt", "untracked.txt", "large.txt", "../outside.txt")
    (root / "untracked.txt").write_text("not in git")
    with (root / "large.txt").open("wb") as stream:
        stream.truncate(10_000_000)
    tracked.add("large.txt")
    for name in cases:
        with subtests.test(name=name):
            manifest["artifacts"] = [name]
            assert any(error.startswith("artifacts[0]:") for error in check_submission(*submission))


def test_links_reject_wrong_hosts_and_model_dataset_mixups(submission, subtests):
    for key, value in (
        ("checkpoint", "https://huggingface.co.evil.test/team/model"),
        ("dataset", "https://huggingface.co/team/model"),
        ("eval_data", "https://huggingface.co/datasets/team/eval/tree/main"),
        ("post", "https://x.com/team"),
    ):
        with subtests.test(key=key):
            case = copy.deepcopy(submission[0])
            case["finetune"][key] = value
            assert any(error.startswith(f"finetune.{key}:") for error in check_submission(case, *submission[1:]))


def test_cli_exit_codes_and_duplicate_yaml_do_not_modify_inputs(submission, capsys):
    manifest, template, root, _ = submission
    yaml = YAML()
    path = root / "competition/submission.yaml"
    yaml.dump(template, path)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.test",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Test template",
        ],
        check=True,
    )
    yaml.dump(manifest, path)
    original = path.read_bytes()
    arguments = ["--root", str(root), "--template-ref", "HEAD"]
    assert main(arguments) == 0
    assert "Manual verification still required" in capsys.readouterr().out
    assert path.read_bytes() == original
    manifest["final_review"] = False
    yaml.dump(manifest, path)
    assert main(arguments) == 1
    path.write_text(path.read_text() + "\nschema: 1\n")
    assert main(arguments) == 2
    assert "duplicate key" in capsys.readouterr().err


def test_writeup_platforms_allow_published_roots_and_reject_unrelated_sites(submission, subtests):
    for url, accepted in (
        ("https://team-demo.lovable.app", True),
        ("https://team-demo.hf.space", True),
        ("https://huggingface.co/spaces/team/demo", True),
        ("https://example.com/draft", False),
        ("https://huggingface.co/team/model", False),
        ("https://demo.lovable.app.evil.test", False),
    ):
        with subtests.test(url=url):
            submission[0]["writeup"] = url
            errors = check_submission(*submission)
            assert any(error.startswith("writeup:") for error in errors) is not accepted


def test_invalid_generation_sources_and_partner_tracks_are_reported(submission):
    submission[0]["finetune"]["generated_with"] = [123]
    submission[0]["partner_tracks"] = ["unknown"]
    submission[0]["partner"]["used"] = "test"
    errors = check_submission(*submission)
    assert any(error.startswith("finetune.generated_with:") for error in errors)
    assert any(error.startswith("partner_tracks:") for error in errors)


def test_cli_reports_missing_template_ref_without_fetching(submission, capsys):
    assert main(["--root", str(submission[2]), "--template-ref", "does-not-exist"]) == 2
    assert "No fetch was performed" in capsys.readouterr().err


def test_eval_orchestrator_command_is_validated(submission):
    manifest, _, tmp_path, _ = submission
    cmd = (
        "python3 -m competition.temp_alloc.halo_env.eval_orchestrator --mode eval --dataset eval.jsonl "
        "--controller-url http://localhost:8000/v1 --controller-model team/base "
        "--vlm-url http://localhost:8001/v1 --vlm-model team/vlm "
        f"--output-dir {tmp_path.parent / 'orch-output'} --seeds 0 1 2"
    )
    manifest["run"]["command"] = cmd
    manifest["finetune"]["eval_command"] = cmd
    assert check_submission(*submission) == []
    manifest["run"]["command"] = cmd.replace("--seeds 0 1 2", "--seeds 0 1")
    assert any(error.startswith("run.command:") for error in check_submission(*submission))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
