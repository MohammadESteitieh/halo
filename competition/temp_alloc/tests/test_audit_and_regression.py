"""Unit tests for near-duplicate audit and general capability regression evaluator."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
from PIL import Image

from competition.temp_alloc.analysis.audit_near_duplicates import (
    compute_ahash64,
    compute_center_crop32_unit,
    compute_dhash64,
    compute_rgb16_unit,
    hamming_distance64,
)
from competition.temp_alloc.halo_env.eval_general_regression import (
    exact_mcnemar_contrast,
    extract_gsm8k_gold,
    numbers_equal,
    parse_gsm8k_prediction,
    parse_mmlu_prediction,
)


def test_gsm8k_parsers_and_equality() -> None:
    gold = extract_gsm8k_gold("Step 1: 12 * 100 = 1200.\n#### 1,200")
    assert gold == Decimal("1200")

    pred, strict = parse_gsm8k_prediction("We compute $1,200.00 total.\nFINAL_ANSWER: $1,200.00")
    assert strict is True
    assert numbers_equal(pred, gold)

    pred_box, strict_box = parse_gsm8k_prediction("Therefore \\boxed{1200}.")
    assert strict_box is False
    assert numbers_equal(pred_box, gold)

    pred_none, strict_none = parse_gsm8k_prediction("No numbers here.")
    assert pred_none is None
    assert strict_none is False
    assert numbers_equal(pred_none, gold) is False


def test_mmlu_parser_variants() -> None:
    assert parse_mmlu_prediction("B") == ("B", True)
    assert parse_mmlu_prediction("(c).") == ("C", True)
    assert parse_mmlu_prediction("The answer is D.") == ("D", False)
    assert parse_mmlu_prediction("After checking options, A is correct.") == ("A", False)
    assert parse_mmlu_prediction("none") == (None, False)


def test_mcnemar_contrast_identical_and_discordant() -> None:
    same = exact_mcnemar_contrast([1, 0, 1, 1], [1, 0, 1, 1], seed=0)
    assert same["diff_a_minus_b"] == 0.0
    assert same["mcnemar_exact_p"] == 1.0
    assert same["ci95_bca"] == [0.0, 0.0]

    diff = exact_mcnemar_contrast([1, 1, 1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0], seed=0)
    assert diff["a_only_wins"] == 6
    assert diff["b_only_wins"] == 0
    assert diff["mcnemar_exact_p"] < 0.05


def test_perceptual_hashes_and_center_crop() -> None:
    rng = np.random.default_rng(7)
    arr1 = rng.integers(0, 256, size=(768, 768, 3), dtype=np.uint8)
    arr2 = rng.integers(0, 256, size=(768, 768, 3), dtype=np.uint8)
    img1 = Image.fromarray(arr1, mode="RGB")
    img2 = Image.fromarray(arr2, mode="RGB")

    assert hamming_distance64(compute_dhash64(img1), compute_dhash64(img1)) == 0
    assert hamming_distance64(compute_ahash64(img1), compute_ahash64(img1)) == 0
    assert hamming_distance64(compute_dhash64(img1), compute_dhash64(img2)) > 5

    v1 = compute_rgb16_unit(img1)
    v2 = compute_rgb16_unit(img2)
    assert abs(float(np.dot(v1, v1)) - 1.0) < 1e-5
    assert float(np.dot(v1, v2)) < 0.5

    c1 = compute_center_crop32_unit(img1)
    c2 = compute_center_crop32_unit(img2)
    assert abs(float(np.dot(c1, c1)) - 1.0) < 1e-5
    assert float(np.dot(c1, c2)) < 0.5
