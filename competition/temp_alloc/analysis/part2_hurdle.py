"""Part 2 two-part hurdle modeling, mechanism diagnostics, and swarm simulation."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import stats
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.model_selection import KFold

from competition.temp_alloc.serving.client import canonical_temperature
from competition.temp_alloc.serving.parser import compute_fallback_count

from .pilot_replay import enumerate_multisets, multiset_to_temperatures

OcclusionRegime = Literal["low", "medium", "high"]
OCCLUSION_REGIMES: tuple[OcclusionRegime, ...] = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class HurdleRow:
    """Single draw observation joined with scene truth and occlusion metadata."""

    scene_id: str
    temperature: float
    valid: int
    parsed_count: float | None
    true_count: float
    log10_truth: float
    signed_log_error: float | None
    visible_fraction: float
    occlusion_regime: OcclusionRegime


@dataclass(frozen=True, slots=True)
class ValidityModelResult:
    """Fitted logistic hurdle component ``P(valid | T, scene_features)``."""

    is_degenerate: bool
    constant_prob: float
    intercept: float
    temperature_coefs: dict[float, float]
    log10_truth_coef: float
    visible_fraction_coef: float
    observed_valid_rate_by_t: dict[float, float]
    predicted_valid_rate_by_t: dict[float, float]


@dataclass(frozen=True, slots=True)
class TemperatureEffectStats:
    """Fixed-effects OLS, Huber, and quantile estimates for one grid temperature."""

    temperature: float
    n_valid: int
    raw_mean_error: float
    raw_std_error: float
    fe_shift_vs_t0: float
    fe_shift_se: float
    fe_shift_p: float
    huber_level: float
    quantile_10: float
    quantile_50: float
    quantile_90: float
    iqr_90_10: float


@dataclass(frozen=True, slots=True)
class TemperaturePairStats:
    """Cross-temperature error cancellation diagnostics for pair ``(T_a, T_b)``."""

    temp_a: float
    temp_b: float
    n_scenes: int
    opposite_sign_scene_rate: float
    opposite_sign_draw_pair_rate: float
    scene_mean_correlation: float | None


@dataclass(frozen=True, slots=True)
class OcclusionSubgroupStats:
    """Temperature error summary inside one occlusion regime."""

    regime: OcclusionRegime
    n_scenes: int
    n_valid_draws: int
    mean_error_by_t: dict[float, float]
    std_error_by_t: dict[float, float]
    best_shared_temp: float


@dataclass(frozen=True, slots=True)
class HurdleSimulationCandidate:
    """Simulated 5-draw swarm loss under the fitted hurdle model."""

    multiset: tuple[int, ...]
    temperatures: tuple[float, ...]
    is_shared: bool
    mean_sle: float
    fallback_rate: float
    sle_by_occlusion: dict[str, float]


@dataclass(frozen=True, slots=True)
class Part2HurdleSummary:
    """Complete Part 2 diagnostic, cross-validation, and pre-registered mix nomination."""

    grid: tuple[float, ...]
    num_scenes: int
    total_draws: int
    valid_draws: int
    fallback_count: float
    validity_model: ValidityModelResult
    temp_effects: dict[float, TemperatureEffectStats]
    fe_omnibus_p: float
    has_direction_reversal: bool
    is_non_monotonic: bool
    quadratic_coef: float
    quadratic_p: float
    quadratic_turning_point: float | None
    pair_diagnostics: tuple[TemperaturePairStats, ...]
    max_opposite_sign_scene_rate: float
    occlusion_subgroups: dict[str, OcclusionSubgroupStats]
    occlusion_interaction_p: float | None
    cv_rmse_scene_only: float
    cv_rmse_with_temp: float
    cv_mse_reduction: float
    sim_best_shared: HurdleSimulationCandidate
    sim_best_mix: HurdleSimulationCandidate
    predicted_advantage: float
    best_subgroup: str | None
    nominated_mix: tuple[float, ...] | None
    null_mechanism: bool
    mechanism_summary: str


def classify_occlusion_regime(visible_fraction: float) -> OcclusionRegime:
    """Map raycast ``visible_fraction`` into ``low``, ``medium``, or ``high`` occlusion."""
    if visible_fraction >= 0.70:
        return "low"
    if visible_fraction >= 0.45:
        return "medium"
    return "high"


def build_hurdle_rows(
    draw_records: Sequence[Mapping[str, Any]],
    scene_metadata: Mapping[str, Mapping[str, Any]],
) -> list[HurdleRow]:
    """Join draw-level JSONL records with scene truth and occlusion metadata."""
    rows: list[HurdleRow] = []
    for rec in draw_records:
        sid = str(rec["scene_id"])
        if sid not in scene_metadata:
            raise ValueError(f"Scene {sid!r} missing from scene_metadata.")
        meta = scene_metadata[sid]
        true_count = float(meta["true_count"])
        if true_count <= 0.0 or not math.isfinite(true_count):
            raise ValueError(f"Invalid true_count for scene {sid!r}: {true_count!r}")
        vis = float(meta["visible_fraction"])
        occ = meta.get("occlusion_regime")
        regime: OcclusionRegime = (
            occ if occ in OCCLUSION_REGIMES else classify_occlusion_regime(vis)
        )
        valid = 1 if bool(rec.get("valid")) and rec.get("parsed_count") else 0
        parsed = float(rec["parsed_count"]) if valid else None
        sle_signed = math.log10(parsed / true_count) if parsed is not None else None
        rows.append(
            HurdleRow(
                scene_id=sid,
                temperature=canonical_temperature(float(rec["T"])),
                valid=valid,
                parsed_count=parsed,
                true_count=true_count,
                log10_truth=math.log10(true_count),
                signed_log_error=sle_signed,
                visible_fraction=vis,
                occlusion_regime=regime,
            )
        )
    return rows


def _fit_logistic_validity(
    rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
) -> tuple[ValidityModelResult, np.ndarray]:
    """Fit ``P(valid | T, log10_truth, visible_fraction)`` and return per-scene/T predictions."""
    y = np.asarray([row.valid for row in rows], dtype=np.int64)
    temps = np.asarray([row.temperature for row in rows], dtype=np.float64)
    log_truth = np.asarray([row.log10_truth for row in rows], dtype=np.float64)
    vis = np.asarray([row.visible_fraction for row in rows], dtype=np.float64)

    observed_by_t = {
        float(t): float(np.mean(y[np.isclose(temps, t, atol=1e-6)]))
        for t in grid
    }
    scene_ids = sorted({row.scene_id for row in rows})
    scene_lookup = {
        sid: next(row for row in rows if row.scene_id == sid)
        for sid in scene_ids
    }

    if len(np.unique(y)) < 2:
        const_p = float(np.mean(y))
        pred_matrix = np.full((len(scene_ids), len(grid)), const_p, dtype=np.float64)
        model_res = ValidityModelResult(
            is_degenerate=True,
            constant_prob=const_p,
            intercept=0.0,
            temperature_coefs={float(t): 0.0 for t in grid},
            log10_truth_coef=0.0,
            visible_fraction_coef=0.0,
            observed_valid_rate_by_t=observed_by_t,
            predicted_valid_rate_by_t={float(t): const_p for t in grid},
        )
        return model_res, pred_matrix

    t_dummies = np.column_stack(
        [np.isclose(temps, t, atol=1e-6).astype(np.float64) for t in grid[1:]]
    )
    X = np.column_stack([t_dummies, log_truth, vis])
    clf = LogisticRegression(C=10.0, max_iter=2000)
    clf.fit(X, y)
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    temp_coefs = {float(grid[0]): 0.0}
    for idx, t in enumerate(grid[1:]):
        temp_coefs[float(t)] = float(coefs[idx])
    truth_coef = float(coefs[len(grid) - 1])
    vis_coef = float(coefs[len(grid)])

    pred_matrix = np.empty((len(scene_ids), len(grid)), dtype=np.float64)
    for s_idx, sid in enumerate(scene_ids):
        s_row = scene_lookup[sid]
        rows_s = []
        for g_idx in range(len(grid)):
            dummy = [1.0 if j == g_idx else 0.0 for j in range(1, len(grid))]
            rows_s.append([*dummy, s_row.log10_truth, s_row.visible_fraction])
        pred_matrix[s_idx] = clf.predict_proba(np.asarray(rows_s, dtype=np.float64))[:, 1]

    pred_by_t = {float(t): float(pred_matrix[:, g_idx].mean()) for g_idx, t in enumerate(grid)}
    model_res = ValidityModelResult(
        is_degenerate=False,
        constant_prob=float(np.mean(y)),
        intercept=intercept,
        temperature_coefs=temp_coefs,
        log10_truth_coef=truth_coef,
        visible_fraction_coef=vis_coef,
        observed_valid_rate_by_t=observed_by_t,
        predicted_valid_rate_by_t=pred_by_t,
    )
    return model_res, pred_matrix


def _cluster_robust_ols(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit OLS via pseudoinverse and compute scene-clustered sandwich covariance."""
    n, p = X.shape
    pinv_x = np.linalg.pinv(X)
    beta = pinv_x @ y
    resid = y - X @ beta

    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters)
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((p, p), dtype=np.float64)
    for cl in unique_clusters:
        mask = clusters == cl
        score = X[mask].T @ resid[mask]
        meat += np.outer(score, score)

    dof_scale = (n_clusters / max(n_clusters - 1, 1)) * ((n - 1) / max(n - p, 1))
    cov = dof_scale * (xtx_inv @ meat @ xtx_inv)
    return beta, cov, resid


def _fit_within_fe_and_robust(
    valid_rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
) -> tuple[
    dict[float, TemperatureEffectStats],
    float,
    bool,
    bool,
    float,
    float,
    float | None,
    dict[str, float],
    dict[float, float],
    np.ndarray,
]:
    """Fit fixed-effects OLS, quadratic FE test, Huber, and quantile regressions."""
    if not valid_rows:
        raise ValueError("Part 2 error regression requires at least one valid draw.")
    scene_ids = sorted({row.scene_id for row in valid_rows})
    scene_to_idx = {sid: idx for idx, sid in enumerate(scene_ids)}
    n_scenes = len(scene_ids)
    n_grid = len(grid)

    y = np.asarray([float(row.signed_log_error) for row in valid_rows], dtype=np.float64)
    temps = np.asarray([row.temperature for row in valid_rows], dtype=np.float64)
    clusters = np.asarray([scene_to_idx[row.scene_id] for row in valid_rows], dtype=np.int64)

    t_ind = np.column_stack([np.isclose(temps, t, atol=1e-6).astype(np.float64) for t in grid[1:]])
    scene_ind = np.zeros((len(valid_rows), n_scenes), dtype=np.float64)
    scene_ind[np.arange(len(valid_rows)), clusters] = 1.0

    # Full fixed-effects OLS: y = sum_i alpha_i * 1[scene=i] + sum_{j>=1} beta_j * 1[T=T_j].
    X_fe = np.hstack([scene_ind, t_ind]) if n_grid > 1 else scene_ind
    beta_fe, cov_fe, resid_fe = _cluster_robust_ols(X_fe, y, clusters)
    alpha_hats = {sid: float(beta_fe[idx]) for idx, sid in enumerate(scene_ids)}
    temp_betas = np.concatenate([[0.0], beta_fe[n_scenes:]]) if n_grid > 1 else np.zeros(1)

    if n_grid > 1:
        sub_beta = beta_fe[n_scenes:]
        sub_cov = cov_fe[n_scenes:, n_scenes:]
        temp_ses = np.concatenate([[0.0], np.sqrt(np.maximum(np.diag(sub_cov), 0.0))])
        wald = float(sub_beta @ np.linalg.pinv(sub_cov) @ sub_beta) if np.any(sub_cov > 0) else 0.0
        df_denom = max(n_scenes - 1, 1)
        f_stat = wald / max(n_grid - 1, 1)
        fe_omnibus_p = float(stats.f.sf(f_stat, n_grid - 1, df_denom))
    else:
        temp_ses = np.zeros(1)
        fe_omnibus_p = 1.0

    # Quadratic temperature trend with scene fixed effects to detect interior turning points.
    if n_grid >= 3:
        X_quad = np.column_stack([scene_ind, temps, temps**2])
        beta_q, cov_q, _ = _cluster_robust_ols(X_quad, y, clusters)
        b1 = float(beta_q[n_scenes])
        b2 = float(beta_q[n_scenes + 1])
        se_b2 = math.sqrt(max(float(cov_q[n_scenes + 1, n_scenes + 1]), 1e-30))
        t_stat_q = abs(b2) / se_b2
        quadratic_p = float(2.0 * stats.t.sf(t_stat_q, df=max(n_scenes - 1, 1)))
        turning_point = (-b1 / (2.0 * b2)) if abs(b2) > 1e-12 else None
    else:
        b2 = 0.0
        quadratic_p = 1.0
        turning_point = None

    diffs = np.diff(temp_betas)
    has_direction_reversal = bool(np.any(diffs > 1e-6) and np.any(diffs < -1e-6))
    in_interior = turning_point is not None and (min(grid) < turning_point < max(grid))
    is_non_monotonic = has_direction_reversal or (in_interior and quadratic_p < 0.05)

    # Robust Huber and quantile regressions with identical fixed-effects design.
    huber = HuberRegressor(fit_intercept=False, max_iter=2000, alpha=1e-4).fit(X_fe, y)
    huber_mean_alpha = float(np.mean(huber.coef_[:n_scenes]))
    huber_betas = np.concatenate([[0.0], huber.coef_[n_scenes:]]) if n_grid > 1 else np.zeros(1)

    q_levels: dict[float, np.ndarray] = {}
    q_mean_alphas: dict[float, float] = {}
    for q in (0.1, 0.5, 0.9):
        qr = QuantileRegressor(quantile=q, alpha=0.0, fit_intercept=False, solver="highs").fit(X_fe, y)
        q_mean_alphas[q] = float(np.mean(qr.coef_[:n_scenes]))
        q_levels[q] = np.concatenate([[0.0], qr.coef_[n_scenes:]]) if n_grid > 1 else np.zeros(1)

    temp_effects: dict[float, TemperatureEffectStats] = {}
    df_t = max(n_scenes - 1, 1)
    for g_idx, temp in enumerate(grid):
        mask = np.isclose(temps, temp, atol=1e-6)
        y_t = y[mask]
        shift = float(temp_betas[g_idx])
        se = float(temp_ses[g_idx])
        p_val = 1.0 if g_idx == 0 or se <= 1e-15 else float(2.0 * stats.t.sf(abs(shift) / se, df=df_t))
        q10 = q_mean_alphas[0.1] + float(q_levels[0.1][g_idx])
        q50 = q_mean_alphas[0.5] + float(q_levels[0.5][g_idx])
        q90 = q_mean_alphas[0.9] + float(q_levels[0.9][g_idx])
        temp_effects[float(temp)] = TemperatureEffectStats(
            temperature=float(temp),
            n_valid=int(np.sum(mask)),
            raw_mean_error=float(np.mean(y_t)) if y_t.size else 0.0,
            raw_std_error=float(np.std(y_t, ddof=1)) if y_t.size > 1 else 0.0,
            fe_shift_vs_t0=shift,
            fe_shift_se=se,
            fe_shift_p=p_val,
            huber_level=huber_mean_alpha + float(huber_betas[g_idx]),
            quantile_10=q10,
            quantile_50=q50,
            quantile_90=q90,
            iqr_90_10=q90 - q10,
        )

    shift_by_t = {float(grid[g_idx]): float(temp_betas[g_idx]) for g_idx in range(n_grid)}
    return (
        temp_effects,
        fe_omnibus_p,
        has_direction_reversal,
        is_non_monotonic,
        b2,
        quadratic_p,
        turning_point,
        alpha_hats,
        shift_by_t,
        resid_fe,
    )


def _compute_pair_diagnostics(
    valid_rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
) -> tuple[tuple[TemperaturePairStats, ...], float]:
    """Measure opposite signed error rates and correlations across every pair ``T_a < T_b``."""
    by_scene_t: dict[tuple[str, float], list[float]] = {}
    scenes = sorted({row.scene_id for row in valid_rows})
    for row in valid_rows:
        if row.signed_log_error is not None:
            by_scene_t.setdefault((row.scene_id, row.temperature), []).append(row.signed_log_error)

    pairs: list[TemperaturePairStats] = []
    max_opp = 0.0
    for idx_a in range(len(grid)):
        for idx_b in range(idx_a + 1, len(grid)):
            ta = float(grid[idx_a])
            tb = float(grid[idx_b])
            means_a: list[float] = []
            means_b: list[float] = []
            draw_pair_opp_rates: list[float] = []
            for sid in scenes:
                vals_a = by_scene_t.get((sid, ta))
                vals_b = by_scene_t.get((sid, tb))
                if not vals_a or not vals_b:
                    continue
                means_a.append(float(np.mean(vals_a)))
                means_b.append(float(np.mean(vals_b)))
                arr_a = np.asarray(vals_a, dtype=np.float64)[:, None]
                arr_b = np.asarray(vals_b, dtype=np.float64)[None, :]
                draw_pair_opp_rates.append(float(np.mean((arr_a * arr_b) < 0.0)))

            n_sc = len(means_a)
            if n_sc == 0:
                pairs.append(
                    TemperaturePairStats(
                        temp_a=ta,
                        temp_b=tb,
                        n_scenes=0,
                        opposite_sign_scene_rate=0.0,
                        opposite_sign_draw_pair_rate=0.0,
                        scene_mean_correlation=None,
                    )
                )
                continue
            arr_ma = np.asarray(means_a, dtype=np.float64)
            arr_mb = np.asarray(means_b, dtype=np.float64)
            opp_scene_rate = float(np.mean((arr_ma * arr_mb) < 0.0))
            opp_draw_rate = float(np.mean(draw_pair_opp_rates))
            max_opp = max(max_opp, opp_scene_rate)
            corr: float | None = None
            if n_sc >= 3 and np.std(arr_ma) > 1e-12 and np.std(arr_mb) > 1e-12:
                corr = float(np.corrcoef(arr_ma, arr_mb)[0, 1])
            pairs.append(
                TemperaturePairStats(
                    temp_a=ta,
                    temp_b=tb,
                    n_scenes=n_sc,
                    opposite_sign_scene_rate=opp_scene_rate,
                    opposite_sign_draw_pair_rate=opp_draw_rate,
                    scene_mean_correlation=corr,
                )
            )
    return tuple(pairs), max_opp


def _compute_occlusion_interactions(
    valid_rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
) -> tuple[dict[str, OcclusionSubgroupStats], float | None]:
    """Summarize subgroup errors and test ``T x occlusion_regime`` interaction."""
    subgroups: dict[str, OcclusionSubgroupStats] = {}
    present_regimes: list[OcclusionRegime] = []
    for regime in OCCLUSION_REGIMES:
        sub_rows = [row for row in valid_rows if row.occlusion_regime == regime]
        if not sub_rows:
            continue
        present_regimes.append(regime)
        sub_scenes = {row.scene_id for row in sub_rows}
        mean_by_t: dict[float, float] = {}
        std_by_t: dict[float, float] = {}
        mse_by_t: dict[float, float] = {}
        for t in grid:
            vals = [float(r.signed_log_error) for r in sub_rows if math.isclose(r.temperature, t, abs_tol=1e-6)]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                mean_by_t[float(t)] = float(arr.mean())
                std_by_t[float(t)] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
                mse_by_t[float(t)] = float(np.mean(arr**2))
            else:
                mean_by_t[float(t)] = 0.0
                std_by_t[float(t)] = 0.0
                mse_by_t[float(t)] = float("inf")
        best_t = min(mse_by_t, key=lambda temp: mse_by_t[temp])
        subgroups[regime] = OcclusionSubgroupStats(
            regime=regime,
            n_scenes=len(sub_scenes),
            n_valid_draws=len(sub_rows),
            mean_error_by_t=mean_by_t,
            std_error_by_t=std_by_t,
            best_shared_temp=best_t,
        )

    if len(present_regimes) < 2 or len(grid) < 2:
        return subgroups, None

    scene_ids = sorted({row.scene_id for row in valid_rows})
    scene_to_idx = {sid: idx for idx, sid in enumerate(scene_ids)}
    n_scenes = len(scene_ids)
    y = np.asarray([float(row.signed_log_error) for row in valid_rows], dtype=np.float64)
    temps = np.asarray([row.temperature for row in valid_rows], dtype=np.float64)
    clusters = np.asarray([scene_to_idx[row.scene_id] for row in valid_rows], dtype=np.int64)

    scene_ind = np.zeros((len(valid_rows), n_scenes), dtype=np.float64)
    scene_ind[np.arange(len(valid_rows)), clusters] = 1.0
    t_ind = np.column_stack([np.isclose(temps, t, atol=1e-6).astype(np.float64) for t in grid[1:]])

    inter_cols: list[np.ndarray] = []
    for regime in present_regimes[1:]:
        occ_mask = np.asarray([row.occlusion_regime == regime for row in valid_rows], dtype=np.float64)
        for j in range(t_ind.shape[1]):
            inter_cols.append(occ_mask * t_ind[:, j])
    X_inter = np.hstack([scene_ind, t_ind, np.column_stack(inter_cols)])
    beta, cov, _ = _cluster_robust_ols(X_inter, y, clusters)
    start_idx = n_scenes + t_ind.shape[1]
    gamma = beta[start_idx:]
    gamma_cov = cov[start_idx:, start_idx:]
    q_dim = len(gamma)
    rank = int(np.linalg.matrix_rank(gamma_cov)) if q_dim > 0 else 0
    if q_dim == 0 or rank == 0:
        return subgroups, None
    wald = float(gamma @ np.linalg.pinv(gamma_cov) @ gamma) if np.any(gamma_cov > 0) else 0.0
    f_stat = wald / max(rank, 1)
    p_inter = float(stats.f.sf(f_stat, rank, max(n_scenes - 1, 1)))
    return subgroups, p_inter


def _run_unseen_scene_cv(
    valid_rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
    *,
    n_folds: int = 5,
    cv_seed: int = 0,
) -> tuple[float, float, float]:
    """Compare 5-fold unseen-scene RMSE between ``scene_features`` alone and ``T + scene_features``."""
    scene_ids = sorted({row.scene_id for row in valid_rows})
    if len(scene_ids) < n_folds:
        raise ValueError(f"Need at least {n_folds} scenes with valid draws for CV, got {len(scene_ids)}.")

    y_all = np.asarray([float(row.signed_log_error) for row in valid_rows], dtype=np.float64)
    temps_all = np.asarray([row.temperature for row in valid_rows], dtype=np.float64)
    row_scenes = np.asarray([row.scene_id for row in valid_rows])

    scene_feats = np.column_stack(
        [
            np.asarray([row.log10_truth for row in valid_rows], dtype=np.float64),
            np.asarray([row.visible_fraction for row in valid_rows], dtype=np.float64),
            np.asarray([row.occlusion_regime == "medium" for row in valid_rows], dtype=np.float64),
            np.asarray([row.occlusion_regime == "high" for row in valid_rows], dtype=np.float64),
        ]
    )
    t_feats = (
        np.column_stack([np.isclose(temps_all, t, atol=1e-6).astype(np.float64) for t in grid[1:]])
        if len(grid) > 1
        else np.empty((len(valid_rows), 0), dtype=np.float64)
    )
    both_feats = np.hstack([scene_feats, t_feats])

    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)
    scene_arr = np.asarray(scene_ids)
    preds_scene = np.empty(len(valid_rows), dtype=np.float64)
    preds_both = np.empty(len(valid_rows), dtype=np.float64)

    for train_idx, val_idx in splitter.split(scene_arr):
        train_sids = set(scene_arr[train_idx].tolist())
        val_sids = set(scene_arr[val_idx].tolist())
        tr_mask = np.isin(row_scenes, list(train_sids))
        va_mask = np.isin(row_scenes, list(val_sids))

        m_scene = Ridge(alpha=1e-4).fit(scene_feats[tr_mask], y_all[tr_mask])
        m_both = Ridge(alpha=1e-4).fit(both_feats[tr_mask], y_all[tr_mask])
        preds_scene[va_mask] = m_scene.predict(scene_feats[va_mask])
        preds_both[va_mask] = m_both.predict(both_feats[va_mask])

    mse_scene = float(np.mean((y_all - preds_scene) ** 2))
    mse_both = float(np.mean((y_all - preds_both) ** 2))
    return math.sqrt(mse_scene), math.sqrt(mse_both), mse_scene - mse_both


def _simulate_swarms(
    rows: Sequence[HurdleRow],
    grid: tuple[float, ...],
    pred_valid_matrix: np.ndarray,
    alpha_hats: Mapping[str, float],
    shift_by_t: Mapping[float, float],
    resid_fe: np.ndarray,
    fallback_count: float,
    *,
    n_sim: int = 1000,
    sim_seed: int = 0,
) -> tuple[HurdleSimulationCandidate, HurdleSimulationCandidate, str | None]:
    """Simulate 5-draw swarms across all 126 multisets from the fitted two-part hurdle."""
    scene_ids = sorted({row.scene_id for row in rows})
    n_scenes = len(scene_ids)
    n_grid = len(grid)
    scene_meta = {sid: next(row for row in rows if row.scene_id == sid) for sid in scene_ids}
    regimes = [scene_meta[sid].occlusion_regime for sid in scene_ids]

    valid_rows = [row for row in rows if row.valid == 1 and row.signed_log_error is not None]
    valid_temps = np.asarray([row.temperature for row in valid_rows], dtype=np.float64)
    global_resid = resid_fe if resid_fe.size else np.zeros(1, dtype=np.float64)
    resid_by_t: list[np.ndarray] = []
    for temp in grid:
        mask = np.isclose(valid_temps, temp, atol=1e-6)
        pool = resid_fe[mask]
        resid_by_t.append(pool if pool.size else global_resid)

    mean_alpha = float(np.mean(list(alpha_hats.values()))) if alpha_hats else 0.0
    mu_matrix = np.empty((n_scenes, n_grid), dtype=np.float64)
    for s_idx, sid in enumerate(scene_ids):
        alpha_s = alpha_hats.get(sid, mean_alpha)
        for g_idx, temp in enumerate(grid):
            mu_matrix[s_idx, g_idx] = alpha_s + shift_by_t[float(temp)]

    fallback_log10 = math.log10(fallback_count)
    truth_log10 = np.asarray([scene_meta[sid].log10_truth for sid in scene_ids], dtype=np.float64)

    # Pre-draw standard Monte Carlo pools per (scene, grid_T, sim, draw_slot=0..4) for CRN variance reduction.
    rng = np.random.default_rng(sim_seed)
    uni_draws = rng.random(size=(n_scenes, n_grid, n_sim, 5))
    is_valid_pool = uni_draws < pred_valid_matrix[:, :, None, None]

    err_pool = np.empty((n_scenes, n_grid, n_sim, 5), dtype=np.float64)
    for g_idx in range(n_grid):
        pool = resid_by_t[g_idx]
        sampled = pool[rng.integers(0, pool.size, size=(n_scenes, n_sim, 5))]
        err_pool[:, g_idx, :, :] = mu_matrix[:, g_idx, None, None] + sampled
    obs_log10_pool = truth_log10[:, None, None, None] + err_pool

    multisets = enumerate_multisets(n_grid=n_grid, swarm_size=5)
    candidates: list[HurdleSimulationCandidate] = []
    for multiset in multisets:
        slot_valid: list[np.ndarray] = []
        slot_vals: list[np.ndarray] = []
        slot_idx = 0
        for g_idx, count in enumerate(multiset):
            for _ in range(count):
                slot_valid.append(is_valid_pool[:, g_idx, :, slot_idx])
                slot_vals.append(obs_log10_pool[:, g_idx, :, slot_idx])
                slot_idx += 1
        valid_5 = np.stack(slot_valid, axis=-1)  # (S, n_sim, 5)
        vals_5 = np.stack(slot_vals, axis=-1)
        valid_count = valid_5.sum(axis=-1)
        vals_inf = np.where(valid_5, vals_5, np.inf)
        sorted_vals = np.sort(vals_inf, axis=-1)

        agg_log10 = np.where(
            valid_count == 5,
            sorted_vals[..., 2],
            np.where(
                valid_count == 4,
                0.5 * (sorted_vals[..., 1] + sorted_vals[..., 2]),
                np.where(valid_count == 3, sorted_vals[..., 1], fallback_log10),
            ),
        )
        sle_scene = ((agg_log10 - truth_log10[:, None]) ** 2).mean(axis=-1)
        fb_scene = (valid_count < 3).mean(axis=-1)

        sle_by_occ: dict[str, float] = {}
        for regime in OCCLUSION_REGIMES:
            occ_indices = [idx for idx, reg in enumerate(regimes) if reg == regime]
            if occ_indices:
                sle_by_occ[regime] = float(sle_scene[occ_indices].mean())

        candidates.append(
            HurdleSimulationCandidate(
                multiset=multiset,
                temperatures=multiset_to_temperatures(multiset, grid),
                is_shared=(max(multiset) == 5),
                mean_sle=float(sle_scene.mean()),
                fallback_rate=float(fb_scene.mean()),
                sle_by_occlusion=sle_by_occ,
            )
        )

    best_shared = min((cand for cand in candidates if cand.is_shared), key=lambda item: item.mean_sle)
    best_mix = min((cand for cand in candidates if not cand.is_shared), key=lambda item: item.mean_sle)

    best_subgroup: str | None = None
    best_sub_adv = float("-inf")
    for regime, mix_loss in best_mix.sle_by_occlusion.items():
        shared_loss = best_shared.sle_by_occlusion.get(regime)
        if shared_loss is not None:
            adv = shared_loss - mix_loss
            if adv > best_sub_adv:
                best_sub_adv = adv
                best_subgroup = regime

    return best_shared, best_mix, best_subgroup


def fit_part2_hurdle(
    draw_records: Sequence[Mapping[str, Any]],
    scene_metadata: Mapping[str, Mapping[str, Any]],
    *,
    grid: Sequence[float] | None = None,
    fallback_count: float | None = None,
    n_folds: int = 5,
    n_sim: int = 1000,
    min_predicted_advantage: float = 1e-4,
    seed: int = 0,
) -> Part2HurdleSummary:
    """Fit the Part 2 two-part hurdle model, run diagnostics/CV, and nominate a mix or record null."""
    rows = build_hurdle_rows(draw_records, scene_metadata)
    if not rows:
        raise ValueError("Cannot fit Part 2 hurdle on empty draw_records.")

    resolved_grid = (
        tuple(sorted({row.temperature for row in rows}))
        if grid is None
        else tuple(canonical_temperature(float(t)) for t in grid)
    )
    scene_ids = sorted({row.scene_id for row in rows})
    truths = [float(scene_metadata[sid]["true_count"]) for sid in scene_ids]
    fb_count = compute_fallback_count(truths) if fallback_count is None else float(fallback_count)

    validity_model, pred_valid_matrix = _fit_logistic_validity(rows, resolved_grid)
    valid_rows = [row for row in rows if row.valid == 1 and row.signed_log_error is not None]

    (
        temp_effects,
        fe_omnibus_p,
        has_direction_reversal,
        is_non_monotonic,
        quad_coef,
        quad_p,
        turning_point,
        alpha_hats,
        shift_by_t,
        resid_fe,
    ) = _fit_within_fe_and_robust(valid_rows, resolved_grid)

    pair_diags, max_opp_rate = _compute_pair_diagnostics(valid_rows, resolved_grid)
    occ_subgroups, occ_inter_p = _compute_occlusion_interactions(valid_rows, resolved_grid)
    cv_rmse_scene, cv_rmse_both, cv_mse_red = _run_unseen_scene_cv(
        valid_rows,
        resolved_grid,
        n_folds=n_folds,
        cv_seed=seed,
    )

    sim_best_shared, sim_best_mix, best_subgroup = _simulate_swarms(
        rows,
        resolved_grid,
        pred_valid_matrix,
        alpha_hats,
        shift_by_t,
        resid_fe,
        fb_count,
        n_sim=n_sim,
        sim_seed=seed,
    )

    predicted_advantage = sim_best_shared.mean_sle - sim_best_mix.mean_sle
    mechanism_evidence = (
        fe_omnibus_p < 0.05
        or cv_mse_red > 0.0
        or (occ_inter_p is not None and occ_inter_p < 0.05)
    )
    signal_supported = predicted_advantage > min_predicted_advantage and mechanism_evidence
    if signal_supported:
        nominated_mix: tuple[float, ...] | None = sim_best_mix.temperatures
        null_mechanism = False
        mechanism_summary = (
            f"Nominated mix {nominated_mix} predicts SLE reduction of {predicted_advantage:.6f} over "
            f"shared T={sim_best_shared.temperatures[0]:.2f} (strongest subgroup={best_subgroup}, "
            f"FE omnibus p={fe_omnibus_p:.4g}, max opposite-sign rate={max_opp_rate:.3f})."
        )
    else:
        nominated_mix = None
        null_mechanism = True
        mechanism_summary = (
            f"Null mechanism recorded: best simulated mix {sim_best_mix.temperatures} yields predicted "
            f"advantage {predicted_advantage:.6f} <= threshold {min_predicted_advantage:.6f} over "
            f"shared T={sim_best_shared.temperatures[0]:.2f} (FE omnibus p={fe_omnibus_p:.4g}, "
            f"CV MSE reduction={cv_mse_red:.6f})."
        )

    return Part2HurdleSummary(
        grid=resolved_grid,
        num_scenes=len(scene_ids),
        total_draws=len(rows),
        valid_draws=len(valid_rows),
        fallback_count=fb_count,
        validity_model=validity_model,
        temp_effects=temp_effects,
        fe_omnibus_p=fe_omnibus_p,
        has_direction_reversal=has_direction_reversal,
        is_non_monotonic=is_non_monotonic,
        quadratic_coef=quad_coef,
        quadratic_p=quad_p,
        quadratic_turning_point=turning_point,
        pair_diagnostics=pair_diags,
        max_opposite_sign_scene_rate=max_opp_rate,
        occlusion_subgroups=occ_subgroups,
        occlusion_interaction_p=occ_inter_p,
        cv_rmse_scene_only=cv_rmse_scene,
        cv_rmse_with_temp=cv_rmse_both,
        cv_mse_reduction=cv_mse_red,
        sim_best_shared=sim_best_shared,
        sim_best_mix=sim_best_mix,
        predicted_advantage=predicted_advantage,
        best_subgroup=best_subgroup,
        nominated_mix=nominated_mix,
        null_mechanism=null_mechanism,
        mechanism_summary=mechanism_summary,
    )
