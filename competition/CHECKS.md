# Submission checks

Run the offline checker from the repository root before handing off the `ft-hf` submission:

```bash
python3 -m competition.check_submission
```

It requires Python 3.12 and `ruamel-yaml`, which are already included in the Halo image. It imports no Halo training code and needs no GPU. For a local Python environment, install `ruamel-yaml` before running it.

The checker reads the official template from your local Git ref named halo/competition. To update that copy, run `git fetch halo competition` yourself. Use `--template-ref <ref>` to select another local copy of the official template; `--root <checkout>` selects a checkout and `--manifest <path>` selects a manifest relative to that root. The checker never fetches, edits files, runs manifest commands, or contacts a URL.

It checks:

- Exact manifest keys and types, duplicate YAML keys, finite measurements, repeat count, seed, and final-review status.
- Model, dataset, writeup, and X-post address formats. A correctly formatted link can still be private or unavailable.
- Local configs, data-generation code, submission description, and artifacts for existence, Git tracking, and the 10 MB file limit.
- Both evaluation commands against the evaluator's declared arguments, including server URL formats, local dataset availability, distinct seeds, and outputs outside the repository.

Command inspection supports direct `python -m competition.temp_alloc.halo_env.eval_controller` and `python competition/temp_alloc/halo_env/eval_controller.py` invocations. Shell wrappers and other evaluators need manual review and are reported as outstanding checks. Omitted evaluation seeds use the evaluator's defaults; explicit seeds must include at least three distinct nonnegative values. Seed `0` is valid.

Exit codes are `0` when no automatic blockers are found, `1` when fields or prerequisites are missing or invalid, and `2` when the manifest or template cannot be read. An unfinished submission is expected to return `1`. `final_review: false` stays unchanged; the team must approve the final submission before setting it to `true`.

A passing check does not certify submission readiness. Verify public access, real measured results, training/evaluation data separation, reproduction from a clean checkout, team and App setup, publication approval, secrets, and repository/history size limits separately. The checker reads the working tree and Git index; it does not prove the files have been committed or pushed.

Run the focused tests with:

```bash
python3 -m pytest -q --confcutdir=competition/tests competition/tests/test_submission_check.py
```
