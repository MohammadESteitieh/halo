"""Offline checks for this project's post-training submission manifest and evaluation commands."""

import argparse
import ast
import contextlib
import io
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


def _check_shape(value, template, path: str = "manifest") -> list[str]:
    if isinstance(template, dict):
        if not isinstance(value, dict):
            return [f"{path}: expected a mapping"]
        if path == "manifest.extra":
            return (
                [f"{path}: keys and values must be strings"]
                if any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items())
                else []
            )
        errors = [f"{path}.{key}: missing key" for key in template.keys() - value.keys()]
        errors += [f"{path}.{key}: unknown key" for key in value.keys() - template.keys()]
        for key in template.keys() & value.keys():
            errors.extend(_check_shape(value[key], template[key], f"{path}.{key}"))
        return errors
    if template is not None and type(value) is not type(template):
        return [f"{path}: expected {type(template).__name__}, got {type(value).__name__}"]
    return []


def _is_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _is_web_url(value: str, hosts: tuple[str, ...] = ()) -> bool:
    try:
        url = urlparse(value)
        return bool(
            url.scheme == "https"
            and url.hostname
            and not url.username
            and not url.password
            and (not hosts or url.hostname in hosts)
            and not any(c.isspace() for c in value)
        )
    except ValueError:
        return False


def _is_writeup_url(value: str) -> bool:
    if not _is_web_url(value):
        return False
    url = urlparse(value)
    return bool(
        url.hostname == "huggingface.co"
        and re.fullmatch(r"/spaces/[\w.-]+/[\w.-]+/?", url.path)
        or url.hostname.endswith((".hf.space", ".lovable.app"))
        or url.hostname == "lovable.dev"
        and url.path.startswith("/projects/")
        and url.path.removeprefix("/projects/")
    )


def _is_hub_reference(value: str, dataset: bool = False) -> bool:
    if "://" in value:
        if not _is_web_url(value, ("huggingface.co",)):
            return False
        path = urlparse(value).path.strip("/")
        if dataset:
            if not path.startswith("datasets/"):
                return False
            path = path.removeprefix("datasets/")
        if urlparse(value).query or urlparse(value).fragment:
            return False
    else:
        path = value
    return bool(re.fullmatch(r"[\w.-]+/[\w.-]+", path))


def _check_file(root: Path, value: str, field: str, tracked: set[str]) -> list[str]:
    path = root / value
    if not value or Path(value).is_absolute() or not path.resolve().is_relative_to(root):
        return [f"{field}: use a repository-relative file path"]
    if not path.is_file():
        return [f"{field}: missing file {value}"]
    errors = []
    if path.is_symlink():
        errors.append(f"{field}: symlink files cannot be submitted")
    if path.stat().st_size >= 10_000_000:
        errors.append(f"{field}: file must be smaller than 10 MB")
    if path.relative_to(root).as_posix() not in tracked:
        errors.append(f"{field}: {value} is not tracked by Git; it will not be submitted")
    return errors


def _build_eval_parser(source: str) -> argparse.ArgumentParser:
    """Read literal argument declarations without importing Halo or executing source."""
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for node in ast.walk(function):
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Attribute)
            or node.func.attr != "add_argument"
        ):
            continue
        flags = [ast.literal_eval(arg) for arg in node.args]
        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg in ("required", "nargs", "action", "choices"):
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
            elif keyword.arg == "type":
                kwargs["type"] = {"int": int, "float": float, "str": str, "Path": str}[keyword.value.id]
        parser.add_argument(*flags, **kwargs)
    return parser


def _check_command(command: str, field: str, root: Path) -> list[str]:
    try:
        words = shlex.split(command)
    except ValueError as exc:
        return [f"{field}: invalid shell quoting ({exc})"]
    if len(words) < 3 or not re.fullmatch(r"python(?:3(?:\.\d+)?)?", words[0]):
        return [f"{field}: checker supports a direct Python evaluation command only"]
    if words[1:3] == ["-m", "competition.temp_alloc.halo_env.eval_controller"]:
        arguments = words[3:]
        source = root / "competition/temp_alloc/halo_env/eval_controller.py"
    elif words[1] == "competition/temp_alloc/halo_env/eval_controller.py":
        arguments = words[2:]
        source = root / "competition/temp_alloc/halo_env/eval_controller.py"
    elif words[1:3] == ["-m", "competition.temp_alloc.halo_env.eval_orchestrator"]:
        arguments = words[3:]
        source = root / "competition/temp_alloc/halo_env/eval_orchestrator.py"
    elif words[1] == "competition/temp_alloc/halo_env/eval_orchestrator.py":
        arguments = words[2:]
        source = root / "competition/temp_alloc/halo_env/eval_orchestrator.py"
    elif words[1:3] == ["-m", "competition.temp_alloc.moe_routing.jev_pipeline"]:
        arguments = words[3:]
        source = root / "competition/temp_alloc/moe_routing/jev_pipeline.py"
        if not arguments or arguments[0] != "eval":
            return [f"{field}: jev_pipeline evaluation command must invoke the 'eval' subcommand"]
        errors = []
        if "--output-dir" not in arguments:
            errors.append(f"{field}: --output-dir is required")
        else:
            od = arguments[arguments.index("--output-dir") + 1]
            if (root / od).resolve().is_relative_to(root):
                errors.append(f"{field}: --output-dir must write outside the repository")
        if "--seeds" in arguments:
            raw_seeds = arguments[arguments.index("--seeds") + 1]
            parsed_seeds = [int(s) for s in raw_seeds.split(",") if s.strip()]
            if len(set(parsed_seeds)) < 3 or any(s < 0 for s in parsed_seeds):
                errors.append(f"{field}: use at least three distinct nonnegative evaluation seeds")
        return errors
    else:
        return [
            f"{field}: checker supports this project's eval_controller, eval_orchestrator, or jev_pipeline only; "
            "review this command manually"
        ]
    try:
        parser = _build_eval_parser(source.read_text())
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            try:
                args = parser.parse_args(arguments)
            except SystemExit:
                return [f"{field}: {stderr.getvalue().strip().splitlines()[-1]}"]
    except (OSError, SyntaxError, ValueError, KeyError, AttributeError, StopIteration) as exc:
        return [f"{field}: cannot read evaluator argument declarations ({exc})"]
    errors = []
    for key in ("controller_url", "vlm_url"):
        val = getattr(args, key, None)
        try:
            url = urlparse(val) if isinstance(val, str) else None
            valid = bool(url and url.scheme in ("http", "https") and url.hostname)
        except ValueError:
            valid = False
        if not valid:
            errors.append(f"{field}: --{key.replace('_', '-')} needs an HTTP(S) server URL")
    for key in ("dataset", "controller_model", "vlm_model", "output_dir"):
        val = getattr(args, key, None)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{field}: --{key.replace('_', '-')} needs a nonempty value")
    if (
        isinstance(getattr(args, "dataset", None), str)
        and args.dataset.strip()
        and not (root / args.dataset).is_file()
    ):
        errors.append(f"{field}: evaluation dataset {args.dataset} is unavailable locally (runtime prerequisite)")
    if (
        isinstance(getattr(args, "output_dir", None), str)
        and args.output_dir.strip()
        and (root / args.output_dir).resolve().is_relative_to(root)
    ):
        errors.append(f"{field}: --output-dir must write outside the repository")
    if args.seeds is not None and (len(set(args.seeds)) < 3 or any(seed < 0 for seed in args.seeds)):
        errors.append(f"{field}: use at least three distinct nonnegative evaluation seeds")
    return errors


def check_submission(manifest: dict, template: dict, root: Path, tracked: set[str]) -> list[str]:
    """Return missing or invalid submission fields without running commands or contacting services."""
    errors = _check_shape(manifest, template)
    if errors:
        return sorted(errors)
    root = root.resolve()
    if manifest["schema"] != 1:
        errors.append("schema: expected 1")
    if manifest["track"] not in {
        f"ft-{model}" for model in ("gpt-oss", "gemma", "mistral", "inkling", "meta", "nemotron", "hf")
    }:
        errors.append("track: this checker supports recognized ft-* post-training tracks only")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest["base_commit"]):
        errors.append("base_commit: expected a 40-character lowercase Git SHA")
    for field in ("title", "description"):
        if not manifest[field].strip():
            errors.append(f"{field}: missing")
    if not _is_hub_reference(manifest["extra"].get("model", "")):
        errors.append("extra.model: missing or invalid Hub model ID")
    run, result, finetune = (manifest[key] for key in ("run", "result", "finetune"))
    if not 1 <= run["gpus"] <= 8:
        errors.append("run.gpus: expected 1 to 8")
    if run["hardware"] not in ("H100", "H200", "B200", "B300", "RTX 6000 PRO"):
        errors.append("run.hardware: unsupported hardware spelling")
    if not _is_number(run["minutes"]) or run["minutes"] <= 0:
        errors.append("run.minutes: missing positive measured runtime")
    for key in ("baseline", "value"):
        if not _is_number(result[key]):
            errors.append(f"result.{key}: missing finite numeric measurement")
    if type(result["repeats"]) is not int or result["repeats"] < 3:
        errors.append("result.repeats: expected an integer of at least 3")
    if type(result["seed"]) is not int or result["seed"] < 0:
        errors.append("result.seed: expected a nonnegative integer (0 is valid)")
    for key in ("metric", "unit", "conditions"):
        if not result[key].strip():
            errors.append(f"result.{key}: missing")
    for index, point in enumerate(result["points"]):
        if (
            not isinstance(point, dict)
            or not isinstance(point.get("label"), str)
            or not point["label"].strip()
            or not all(_is_number(point.get(key)) for key in ("baseline", "value"))
        ):
            errors.append(f"result.points[{index}]: expected label and finite baseline/value numbers")
    for key in ("checkpoint", "dataset", "eval_data"):
        if not _is_hub_reference(finetune[key], dataset=key != "checkpoint"):
            errors.append(f"finetune.{key}: missing or invalid Hugging Face repository ID/URL")
    if not _is_writeup_url(manifest["writeup"]):
        errors.append("writeup: missing Hugging Face Space or Lovable HTTPS URL")
    if not _is_web_url(finetune["post"], ("x.com", "www.x.com", "twitter.com", "www.twitter.com")) or not re.fullmatch(
        r"/[^/]+/status/\d+/?", urlparse(finetune["post"]).path
    ):
        errors.append("finetune.post: missing X post URL")
    for section, key in (("run", "config"), ("finetune", "recipe"), ("finetune", "dataset_code")):
        errors.extend(_check_file(root, manifest[section][key], f"{section}.{key}", tracked))
    if not finetune["command"].strip():
        errors.append("finetune.command: missing training command")
    for section, key in (("run", "command"), ("finetune", "eval_command")):
        errors.extend(_check_command(manifest[section][key], f"{section}.{key}", root))
    for key in ("artifacts", "builds_on", "trajectories", "partner_tracks"):
        if any(not isinstance(value, str) or not value.strip() for value in manifest[key]):
            errors.append(f"{key}: entries must be nonempty strings")
    if any(not isinstance(value, str) or not value.strip() for value in finetune["generated_with"]):
        errors.append("finetune.generated_with: entries must be nonempty strings")
    if not manifest["artifacts"]:
        errors.append("artifacts: no result files listed")
    for index, value in enumerate(manifest["artifacts"]):
        if isinstance(value, str):
            errors.extend(_check_file(root, value, f"artifacts[{index}]", tracked))
    if not manifest["agents"] or any(
        not isinstance(agent, dict)
        or set(agent) != {"name", "model"}
        or any(not isinstance(v, str) or not v.strip() for v in agent.values())
        for agent in manifest["agents"]
    ):
        errors.append("agents: list each coding agent with its name and model")
    if manifest["partner_tracks"] and not manifest["partner"]["used"].strip():
        errors.append("partner.used: describe the partner platforms used")
    for partner in manifest["partner_tracks"]:
        if partner not in ("modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"):
            errors.append(f"partner_tracks: unknown partner {partner!r}")
    if not manifest["final_review"]:
        errors.append("final_review: false; the team must approve the final submission before changing it")
    errors.extend(_check_file(root, "competition/SUBMISSION.md", "submission description", tracked))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", default="competition/submission.yaml", help="Path relative to --root")
    parser.add_argument(
        "--template-ref", default="halo/competition", help="Local Git ref containing the official template"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    yaml = YAML(typ="safe")
    yaml.allow_duplicate_keys = False
    try:
        template_text = subprocess.check_output(
            ["git", "-C", str(root), "show", f"{args.template_ref}:competition/submission.yaml"],
            stderr=subprocess.PIPE,
            text=True,
        )
        tracked = set(
            subprocess.check_output(
                ["git", "-c", "core.fsmonitor=false", "-C", str(root), "ls-files", "-z"], text=True
            ).split("\0")
        )
        template = yaml.load(template_text)
        manifest = yaml.load((root / args.manifest).read_text())
        errors = check_submission(manifest, template, root, tracked)
    except (OSError, subprocess.CalledProcessError, YAMLError, ValueError, TypeError, KeyError) as exc:
        sys.stderr.write(
            f"Cannot check submission: {exc}\nUse a local --template-ref containing the official template. No fetch was performed.\n"
        )
        return 2
    sys.stdout.write(f"Template: {args.template_ref}:competition/submission.yaml (local; freshness not checked)\n")
    for error in errors:
        sys.stdout.write(f"- {error}\n")
    sys.stdout.write(f"\n{len(errors)} outstanding checks.\n" if errors else "\nNo automatic blockers found.\n")
    sys.stdout.write(
        "Manual verification still required: public model/data/writeup access, real measurements, data separation, "
        "clean-checkout reproduction, team/App setup, publication approval, and repository/history limits. "
        "Commands and URLs were not executed or contacted.\n"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
