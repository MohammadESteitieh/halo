"""Primary scoring metrics, paired BCa bootstrap, Holm-Bonferroni, and power calculation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np
from scipy import stats

Verdict = Literal["superior", "inferior", "equivalent", "inconclusive"]


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    """Paired whole-scene comparison of ``losses_a - losses_b`` via BCa and Wilcoxon."""

    n_scenes: int
    mean_a: float
    mean_b: float
    mean_diff: float
    ci_low: float
    ci_high: float
    alpha: float
    n_boot: int
    seed: int
    z0: float
    acceleration: float
    wilcoxon_stat: float
    wilcoxon_p: float
    equivalent: bool | None
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class SampleSizeResult:
    """Post-pilot power calculation clamped to the confirmatory bounds."""

    n_conf: int
    raw_n: int
    s_d: float
    delta_min: float
    min_n: int
    max_n: int
    clamped: bool


@overload
def squared_log_error(est: float, truth: float) -> float: ...


@overload
def squared_log_error(est: Sequence[float] | np.ndarray, truth: Sequence[float] | np.ndarray) -> np.ndarray: ...


def squared_log_error(
    est: float | Sequence[float] | np.ndarray,
    truth: float | Sequence[float] | np.ndarray,
) -> float | np.ndarray:
    """Compute squared base-10 log error ``(log10(est / truth)) ** 2``."""
    scalar_input = np.isscalar(est) and np.isscalar(truth)
    est_arr = np.asarray(est, dtype=np.float64)
    truth_arr = np.asarray(truth, dtype=np.float64)
    if np.any(~np.isfinite(est_arr)) or np.any(est_arr <= 0.0):
        raise ValueError("All estimates must be finite and strictly positive.")
    if np.any(~np.isfinite(truth_arr)) or np.any(truth_arr <= 0.0):
        raise ValueError("All truths must be finite and strictly positive.")
    sle = (np.log10(est_arr / truth_arr)) ** 2
    return float(sle) if scalar_input else sle


def rmse_log10(estimates: Sequence[float] | np.ndarray, truths: Sequence[float] | np.ndarray) -> float:
    """Compute ``sqrt(mean(squared_log_error(estimates, truths)))``."""
    est_arr = np.asarray(estimates, dtype=np.float64)
    truth_arr = np.asarray(truths, dtype=np.float64)
    if est_arr.ndim != 1 or truth_arr.ndim != 1 or est_arr.shape[0] != truth_arr.shape[0]:
        raise ValueError("estimates and truths must be 1D arrays of equal length.")
    if est_arr.size == 0:
        raise ValueError("estimates and truths must be non-empty.")
    return float(np.sqrt(np.mean(squared_log_error(est_arr, truth_arr))))


def mae_beans(estimates: Sequence[float] | np.ndarray, truths: Sequence[float] | np.ndarray) -> float:
    """Compute mean absolute error in bean units."""
    est_arr = np.asarray(estimates, dtype=np.float64)
    truth_arr = np.asarray(truths, dtype=np.float64)
    if est_arr.ndim != 1 or truth_arr.ndim != 1 or est_arr.shape[0] != truth_arr.shape[0]:
        raise ValueError("estimates and truths must be 1D arrays of equal length.")
    if est_arr.size == 0:
        raise ValueError("estimates and truths must be non-empty.")
    return float(np.mean(np.abs(est_arr - truth_arr)))


def check_equivalence(ci_low: float, ci_high: float, margin: float) -> bool:
    """Return True when the two-sided difference CI lies strictly inside ``(-margin, +margin)``."""
    if margin <= 0.0 or not math.isfinite(margin):
        raise ValueError(f"Equivalence margin must be finite and positive, got {margin!r}.")
    return bool(ci_low > -margin and ci_high < margin)


def _bca_quantile_level(z0: float, acc: float, z_target: float) -> float:
    """Evaluate Efron's BCa adjusted quantile level in ``[0, 1]``."""
    adj = z0 + z_target
    denom = 1.0 - acc * adj
    if denom <= 1e-12:
        return 1.0 if adj > 0.0 else 0.0
    return float(stats.norm.cdf(z0 + adj / denom))


def bca_paired_bootstrap(
    losses_a: Sequence[float] | np.ndarray,
    losses_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
    equivalence_margin: float | None = None,
) -> PairedBootstrapResult:
    """Compute exact BCa paired whole-scene bootstrap CI on ``mean(losses_a - losses_b)`` and Wilcoxon test."""
    arr_a = np.asarray(losses_a, dtype=np.float64)
    arr_b = np.asarray(losses_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError("losses_a and losses_b must be 1D arrays of equal length.")
    n_scenes = int(arr_a.shape[0])
    if n_scenes < 2:
        raise ValueError(f"Paired bootstrap requires at least 2 scenes, got {n_scenes}.")
    if n_boot < 100:
        raise ValueError(f"n_boot must be >= 100 for stable BCa quantiles, got {n_boot}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    if equivalence_margin is not None and (equivalence_margin <= 0.0 or not math.isfinite(equivalence_margin)):
        raise ValueError(f"equivalence_margin must be positive and finite, got {equivalence_margin!r}.")

    diffs = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    theta_hat = float(np.mean(diffs))

    # Jackknife influence values for the mean simplify to (d_i - mean(d)).
    influence = diffs - theta_hat
    sum_sq = float(np.sum(influence**2))
    if sum_sq <= 1e-30:
        if np.all(diffs == 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
        equivalent = check_equivalence(theta_hat, theta_hat, equivalence_margin) if equivalence_margin else None
        if theta_hat < 0.0:
            verdict: Verdict = "superior"
        elif theta_hat > 0.0:
            verdict = "inferior"
        elif equivalent:
            verdict = "equivalent"
        else:
            verdict = "inconclusive"
        return PairedBootstrapResult(
            n_scenes=n_scenes,
            mean_a=mean_a,
            mean_b=mean_b,
            mean_diff=theta_hat,
            ci_low=theta_hat,
            ci_high=theta_hat,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            z0=0.0,
            acceleration=0.0,
            wilcoxon_stat=w_stat,
            wilcoxon_p=w_p,
            equivalent=equivalent,
            verdict=verdict,
        )

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    batch_size = min(n_boot, 2048)
    for start in range(0, n_boot, batch_size):
        end = min(n_boot, start + batch_size)
        idx = rng.integers(0, n_scenes, size=(end - start, n_scenes))
        boot_means[start:end] = diffs[idx].mean(axis=1)

    prop_less = (float(np.sum(boot_means < theta_hat)) + 0.5 * float(np.sum(boot_means == theta_hat))) / n_boot
    prop_clipped = float(np.clip(prop_less, 1.0 / (2.0 * n_boot), 1.0 - 1.0 / (2.0 * n_boot)))
    z0 = float(stats.norm.ppf(prop_clipped))
    acc = float(np.sum(influence**3) / (6.0 * (sum_sq**1.5)))

    z_low = float(stats.norm.ppf(alpha / 2.0))
    z_high = float(stats.norm.ppf(1.0 - alpha / 2.0))
    q_low = float(np.clip(_bca_quantile_level(z0, acc, z_low), 0.0, 1.0))
    q_high = float(np.clip(_bca_quantile_level(z0, acc, z_high), 0.0, 1.0))
    if q_low > q_high:
        q_low, q_high = q_high, q_low

    ci_low = float(np.quantile(boot_means, q_low))
    ci_high = float(np.quantile(boot_means, q_high))

    if np.all(diffs == 0.0):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)

    equivalent = check_equivalence(ci_low, ci_high, equivalence_margin) if equivalence_margin is not None else None
    if ci_high < 0.0:
        verdict = "superior"
    elif ci_low > 0.0:
        verdict = "inferior"
    elif equivalent:
        verdict = "equivalent"
    else:
        verdict = "inconclusive"

    return PairedBootstrapResult(
        n_scenes=n_scenes,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=theta_hat,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        z0=z0,
        acceleration=acc,
        wilcoxon_stat=wilcoxon_stat,
        wilcoxon_p=wilcoxon_p,
        equivalent=equivalent,
        verdict=verdict,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return step-down Holm-Bonferroni adjusted p-values in input order."""
    m = len(p_values)
    if m == 0:
        return []
    for p_val in p_values:
        if not (0.0 <= p_val <= 1.0) or not math.isfinite(p_val):
            raise ValueError(f"p-value must lie in [0, 1], got {p_val!r}.")
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = (m - rank) * float(p_val)
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def holm_bonferroni_mapping(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return step-down Holm-Bonferroni adjusted p-values keyed by contrast name."""
    keys = list(p_values.keys())
    adj = holm_bonferroni([p_values[key] for key in keys])
    return dict(zip(keys, adj, strict=True))


def compute_confirmatory_sample_size(
    pilot_diffs: Sequence[float] | np.ndarray,
    delta_min: float,
    *,
    min_n: int = 60,
    max_n: int = 150,
) -> SampleSizeResult:
    """Compute ``ceil(10.51 * (s_d / delta_min)**2)`` clamped to ``[min_n, max_n]``."""
    if delta_min <= 0.0 or not math.isfinite(delta_min):
        raise ValueError(f"delta_min must be finite and positive, got {delta_min!r}.")
    if min_n < 2 or max_n < min_n:
        raise ValueError(f"Invalid clamp bounds [{min_n}, {max_n}].")
    diffs = np.asarray(pilot_diffs, dtype=np.float64)
    if diffs.ndim != 1 or diffs.size < 2:
        raise ValueError("pilot_diffs must be a 1D array with at least 2 scenes.")
    s_d = float(np.std(diffs, ddof=1))
    raw_n = math.ceil(10.51 * ((s_d / delta_min) ** 2))
    n_conf = max(min_n, min(max_n, raw_n))
    return SampleSizeResult(
        n_conf=n_conf,
        raw_n=raw_n,
        s_d=s_d,
        delta_min=delta_min,
        min_n=min_n,
        max_n=max_n,
        clamped=(n_conf != raw_n),
    )
