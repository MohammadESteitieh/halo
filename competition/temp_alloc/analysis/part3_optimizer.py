"""Part 3 Ridge quadratic surrogate, equal-budget candidate proposal, and dev_val freezing."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

from competition.temp_alloc.serving.client import canonical_temperature
from competition.temp_alloc.serving.parser import aggregate_swarm

from .metrics import mae_beans, rmse_log10, squared_log_error


@dataclass(frozen=True, slots=True)
class QuadraticSurrogate:
    """Fitted quadratic surrogate ``c + w^T phi(sort(t))`` in sorted 5D temperature space."""

    alpha: float
    loo_rmse: float
    in_sample_r2: float
    intercept: float
    coef: np.ndarray  # shape (20,): 5 linear + 5 squared + 10 pairwise (i < j)
    alphas_tested: tuple[float, ...]
    loo_mse_by_alpha: dict[float, float]

    def predict(self, temperatures: Sequence[float] | np.ndarray) -> np.ndarray | float:
        """Evaluate surrogate prediction on one vector ``(5,)`` or batch ``(N, 5)``."""
        arr = np.asarray(temperatures, dtype=np.float64)
        single = arr.ndim == 1
        mat = np.sort(arr[None, :] if single else arr, axis=1)
        phi = build_quadratic_features(mat)
        preds = self.intercept + phi @ self.coef
        return float(preds[0]) if single else preds

    def gradient(self, temperatures: Sequence[float]) -> np.ndarray:
        """Compute exact analytical gradient in the input coordinate order."""
        arr = np.asarray(temperatures, dtype=np.float64)
        perm = np.argsort(arr, kind="mergesort")
        t = arr[perm]
        grad = self.coef[:5].copy()
        grad += 2.0 * self.coef[5:10] * t
        pair_idx = 10
        for i in range(5):
            for j in range(i + 1, 5):
                w = self.coef[pair_idx]
                grad[i] += w * t[j]
                grad[j] += w * t[i]
                pair_idx += 1
        grad_in_order = np.empty_like(grad)
        grad_in_order[perm] = grad
        return grad_in_order


@dataclass(frozen=True, slots=True)
class CandidatePool:
    """Equal-budget ``dev_val`` candidate sets for 1D shared and 5D sorted allocations."""

    t_cap: float
    candidates_1d: tuple[tuple[float, ...], ...]
    candidates_5d: tuple[tuple[float, ...], ...]
    surrogate_1d_opt: tuple[float, ...]
    surrogate_5d_opt: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EvaluatedCandidate:
    """Scored candidate allocation on the held-out ``dev_val`` split."""

    arm_id: str
    family: str  # "1d" or "5d"
    temperatures: tuple[float, ...]
    mean_sle: float
    rmse_log10: float
    mean_mae_beans: float
    fallback_rate: float
    scene_estimates: np.ndarray
    scene_sle: np.ndarray


@dataclass(frozen=True, slots=True)
class DevValFreezeResult:
    """Frozen Part 3 allocations and dev-fitted bias correction factor before confirmatory."""

    fallback_count: float
    evaluated_1d: tuple[EvaluatedCandidate, ...]
    evaluated_5d: tuple[EvaluatedCandidate, ...]
    best_1d: EvaluatedCandidate
    best_5d: EvaluatedCandidate
    t_star_1d: tuple[float, ...]
    t_star_5d: tuple[float, ...]
    b_hat: float
    bias_corrected_1d_mean_sle: float
    bias_corrected_1d_rmse: float


def build_quadratic_features(vectors: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Build 20 quadratic features ``[t_1..t_5, t_1^2..t_5^2, t_i*t_j (i<j)]`` over sorted vectors."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected shape (N, 5), got {arr.shape}.")
    sorted_t = np.sort(arr, axis=1)
    linear = sorted_t
    squared = sorted_t**2
    pairwise = np.column_stack([sorted_t[:, i] * sorted_t[:, j] for i in range(5) for j in range(i + 1, 5)])
    return np.hstack([linear, squared, pairwise])


def fit_quadratic_surrogate(
    allocations: Sequence[Sequence[float]] | np.ndarray,
    losses: Sequence[float] | np.ndarray,
    *,
    alphas: Sequence[float] | None = None,
) -> QuadraticSurrogate:
    """Fit a Ridge-regularized 21-parameter quadratic surrogate with LOO-CV penalty selection."""
    X = build_quadratic_features(allocations)
    y = np.asarray(losses, dtype=np.float64)
    if X.shape[0] != y.shape[0] or X.shape[0] < 3:
        raise ValueError(f"Need matching lengths >= 3 for LOO-CV surrogate, got {X.shape[0]} and {y.shape[0]}.")

    alpha_grid = tuple(float(a) for a in (alphas if alphas is not None else np.logspace(-4, 4, 33)))
    loo = LeaveOneOut()
    loo_mse_by_alpha: dict[float, float] = {}

    for alpha in alpha_grid:
        sq_errors: list[float] = []
        for train_idx, val_idx in loo.split(X):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[train_idx])
            X_va = scaler.transform(X[val_idx])
            model = Ridge(alpha=alpha, fit_intercept=True)
            model.fit(X_tr, y[train_idx])
            pred = float(model.predict(X_va)[0])
            sq_errors.append((float(y[val_idx[0]]) - pred) ** 2)
        loo_mse_by_alpha[alpha] = float(np.mean(sq_errors))

    best_alpha = min(alpha_grid, key=lambda a: loo_mse_by_alpha[a])
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X)
    model_full = Ridge(alpha=best_alpha, fit_intercept=True).fit(X_scaled, y)

    # Fold standardization back into raw quadratic feature space for analytical gradient/eval.
    scales = np.where(scaler_full.scale_ > 0.0, scaler_full.scale_, 1.0)
    raw_coef = model_full.coef_ / scales
    raw_intercept = float(model_full.intercept_ - np.sum(raw_coef * scaler_full.mean_))

    preds_full = raw_intercept + X @ raw_coef
    ss_res = float(np.sum((y - preds_full) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else 1.0

    return QuadraticSurrogate(
        alpha=best_alpha,
        loo_rmse=math.sqrt(loo_mse_by_alpha[best_alpha]),
        in_sample_r2=r2,
        intercept=raw_intercept,
        coef=raw_coef,
        alphas_tested=alpha_grid,
        loo_mse_by_alpha=loo_mse_by_alpha,
    )


def minimize_surrogate_1d(surrogate: QuadraticSurrogate, t_cap: float) -> tuple[float, float]:
    """Find the continuous minimizer of ``surrogate([t, t, t, t, t])`` on ``[0, t_cap]``."""
    grid_pts = np.linspace(0.0, t_cap, 501)
    grid_vecs = np.repeat(grid_pts[:, None], 5, axis=1)
    grid_vals = np.asarray(surrogate.predict(grid_vecs), dtype=np.float64)
    best_idx = int(np.argmin(grid_vals))
    left = float(grid_pts[max(0, best_idx - 2)])
    right = float(grid_pts[min(len(grid_pts) - 1, best_idx + 2)])
    res = optimize.minimize_scalar(
        lambda t: float(surrogate.predict([t, t, t, t, t])),
        bounds=(left, right),
        method="bounded",
    )
    opt_t = float(np.clip(res.x, 0.0, t_cap))
    return opt_t, float(surrogate.predict([opt_t] * 5))


def _project_sorted_box(vec: Sequence[float] | np.ndarray, t_cap: float, round_decimals: int = 4) -> tuple[float, ...]:
    """Clip coordinates into ``[0, t_cap]``, sort ascending, and round cleanly."""
    clipped = np.clip(np.asarray(vec, dtype=np.float64), 0.0, t_cap)
    sorted_v = np.sort(clipped)
    return tuple(round(float(x), round_decimals) for x in sorted_v)


def minimize_surrogate_5d(
    surrogate: QuadraticSurrogate,
    t_cap: float,
    *,
    starts: Sequence[Sequence[float]] = (),
    n_random_starts: int = 8,
    seed: int = 0,
) -> list[tuple[tuple[float, ...], float]]:
    """Run multi-start constrained SLSQP on ``0 <= t_1 <= ... <= t_5 <= t_cap``."""
    rng = np.random.default_rng(seed)
    all_starts: list[np.ndarray] = [np.sort(np.asarray(s, dtype=np.float64)) for s in starts]
    all_starts.extend(np.full(5, t_cap * frac, dtype=np.float64) for frac in (0.0, 0.25, 0.5, 0.75, 1.0))
    for _ in range(n_random_starts):
        all_starts.append(np.sort(rng.uniform(0.0, t_cap, size=5)))

    bounds = [(0.0, float(t_cap))] * 5
    # Enforce t_{i+1} - t_i >= 0 along sorted coordinates.
    constraints = [{"type": "ineq", "fun": lambda x: np.diff(x)}]
    seen: dict[tuple[float, ...], float] = {}
    for start in all_starts:
        x0 = np.sort(np.clip(start, 0.0, t_cap))
        res = optimize.minimize(
            lambda x: float(surrogate.predict(x)),
            x0=x0,
            jac=lambda x: surrogate.gradient(x),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 200},
        )
        cand = _project_sorted_box(res.x, t_cap=t_cap)
        val = float(surrogate.predict(cand))
        if cand not in seen or val < seen[cand]:
            seen[cand] = val

    return sorted(seen.items(), key=lambda pair: pair[1])


def propose_1d_candidates(
    t_cap: float,
    surrogate: QuadraticSurrogate | None = None,
    *,
    n_candidates: int = 20,
    round_decimals: int = 4,
) -> tuple[tuple[float, ...], ...]:
    """Propose ``n_candidates`` distinct shared vectors ``(t, t, t, t, t)`` across ``[0, t_cap]``."""
    if n_candidates < 2:
        raise ValueError("n_candidates must be >= 2.")
    selected: list[float] = []
    seen: set[float] = set()

    def _add(val: float) -> None:
        rounded = round(float(np.clip(val, 0.0, t_cap)), round_decimals)
        if rounded not in seen:
            seen.add(rounded)
            selected.append(rounded)

    n_surr = min(5, max(0, n_candidates - 2)) if surrogate is not None else 0
    n_grid = max(2, n_candidates - n_surr)
    for pt in np.linspace(0.0, t_cap, n_grid):
        if len(selected) >= n_candidates:
            break
        _add(float(pt))

    if surrogate is not None:
        opt_t, _ = minimize_surrogate_1d(surrogate, t_cap)
        _add(opt_t)
        for delta in (-0.05, 0.05, -0.02, 0.02):
            if len(selected) >= n_candidates:
                break
            _add(opt_t + delta)

    dense_idx = 0
    dense_grid = np.linspace(0.0, t_cap, max(n_candidates * 10, 200))
    while len(selected) < n_candidates and dense_idx < len(dense_grid):
        _add(float(dense_grid[dense_idx]))
        dense_idx += 1

    selected_sorted = sorted(selected[:n_candidates])
    return tuple((val, val, val, val, val) for val in selected_sorted)


def propose_5d_candidates(
    t_cap: float,
    pilot_allocations: Sequence[Sequence[float]],
    pilot_losses: Sequence[float],
    surrogate: QuadraticSurrogate,
    *,
    n_candidates: int = 20,
    round_decimals: int = 4,
    seed: int = 0,
) -> tuple[tuple[float, ...], ...]:
    """Propose ``n_candidates`` sorted 5D vectors from top grid multisets, surrogate optima, and trust regions."""
    if n_candidates < 2:
        raise ValueError("n_candidates must be >= 2.")
    ranked_idx = np.argsort(np.asarray(pilot_losses, dtype=np.float64))
    top_pilot = [_project_sorted_box(pilot_allocations[idx], t_cap, round_decimals) for idx in ranked_idx[:8]]
    optima = minimize_surrogate_5d(surrogate, t_cap, starts=top_pilot, seed=seed)

    selected: list[tuple[float, ...]] = []
    seen: set[tuple[float, ...]] = set()

    def _try_add(cand: Sequence[float]) -> None:
        if len(selected) >= n_candidates:
            return
        proj = _project_sorted_box(cand, t_cap, round_decimals)
        if proj not in seen:
            seen.add(proj)
            selected.append(proj)

    # Seed with continuous surrogate minimizers first, then top pilot grid multisets.
    for cand, _ in optima[:4]:
        _try_add(cand)
    for cand in top_pilot[:6]:
        _try_add(cand)

    # Local trust-region perturbations around the surrogate optimum and top pilot allocation.
    rng = np.random.default_rng(seed)
    anchors = [optima[0][0], top_pilot[0]]
    for radius in (0.04, 0.08, 0.15):
        for anchor in anchors:
            anchor_arr = np.asarray(anchor, dtype=np.float64)
            for _ in range(4):
                if len(selected) >= n_candidates:
                    break
                pert = anchor_arr + rng.normal(0.0, radius, size=5)
                _try_add(pert)

    # Backfill deterministically with diverse sorted spreads inside [0, t_cap] if duplicates collapsed.
    while len(selected) < n_candidates:
        _try_add(rng.uniform(0.0, t_cap, size=5))

    return tuple(selected[:n_candidates])


def build_candidate_pool(
    t_cap: float,
    pilot_allocations: Sequence[Sequence[float]],
    pilot_losses: Sequence[float],
    surrogate: QuadraticSurrogate,
    *,
    b_eval: int = 20,
    seed: int = 0,
) -> CandidatePool:
    """Generate equal-budget ``b_eval`` 1D and 5D candidate pools ready for ``dev_val`` evaluation."""
    cands_1d = propose_1d_candidates(t_cap, surrogate=surrogate, n_candidates=b_eval)
    cands_5d = propose_5d_candidates(
        t_cap,
        pilot_allocations,
        pilot_losses,
        surrogate,
        n_candidates=b_eval,
        seed=seed,
    )
    opt_1d_scalar, _ = minimize_surrogate_1d(surrogate, t_cap)
    opt_1d_vec = _project_sorted_box([opt_1d_scalar] * 5, t_cap)
    opt_5d_vec = minimize_surrogate_5d(surrogate, t_cap, seed=seed)[0][0]
    return CandidatePool(
        t_cap=float(t_cap),
        candidates_1d=cands_1d,
        candidates_5d=cands_5d,
        surrogate_1d_opt=opt_1d_vec,
        surrogate_5d_opt=opt_5d_vec,
    )


def apply_bias_correction(estimate: float | np.ndarray, b_hat: float) -> float | np.ndarray:
    """Apply dev-fitted multiplicative log-bias correction ``estimate * 10 ** (-b_hat)``."""
    factor = 10.0 ** (-float(b_hat))
    if np.isscalar(estimate):
        return float(estimate) * factor
    return np.asarray(estimate, dtype=np.float64) * factor


def evaluate_dev_val_candidates(
    draw_records: Sequence[Mapping[str, Any]],
    scene_truths: Mapping[str, float | int],
    *,
    arm_vectors: Mapping[str, Sequence[float]],
    arm_families: Mapping[str, str],
    fallback_count: float,
) -> DevValFreezeResult:
    """Evaluate equal-budget ``dev_val`` candidates and freeze ``t*_1d``, ``t*_5d``, and ``b_hat``."""
    if not draw_records:
        raise ValueError("draw_records must be non-empty.")
    scene_ids = sorted(scene_truths.keys())
    truths = np.asarray([float(scene_truths[sid]) for sid in scene_ids], dtype=np.float64)
    if np.any(truths <= 0.0):
        raise ValueError("All scene_truths must be positive.")

    draws_by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for rec in draw_records:
        arm_id = str(rec["arm_id"])
        sid = str(rec["scene_id"])
        if arm_id not in arm_vectors or sid not in scene_truths:
            continue
        draw_idx = int(rec["draw_idx"])
        draws_by_key[(arm_id, sid, draw_idx)] = rec

    evaluated_1d: list[EvaluatedCandidate] = []
    evaluated_5d: list[EvaluatedCandidate] = []
    for arm_id, temps in arm_vectors.items():
        family = arm_families[arm_id]
        expected_draws = len(temps)
        estimates: list[float] = []
        used_fb: list[bool] = []
        for sid in scene_ids:
            valid_guesses: list[int] = []
            seen_draws = 0
            for d_idx in range(expected_draws):
                rec = draws_by_key.get((arm_id, sid, d_idx))
                if rec is None:
                    continue
                seen_draws += 1
                if bool(rec.get("valid")) and rec.get("parsed_count"):
                    valid_guesses.append(int(rec["parsed_count"]))
            if seen_draws != expected_draws:
                raise ValueError(
                    f"Incomplete dev_val draws for arm={arm_id!r}, scene={sid!r}: "
                    f"expected {expected_draws}, got {seen_draws}."
                )
            agg = aggregate_swarm(valid_guesses, fallback_count)
            estimates.append(agg.estimate)
            used_fb.append(agg.used_fallback)
        est_arr = np.asarray(estimates, dtype=np.float64)
        sle_arr = squared_log_error(est_arr, truths)
        cand = EvaluatedCandidate(
            arm_id=arm_id,
            family=family,
            temperatures=tuple(canonical_temperature(t) for t in temps),
            mean_sle=float(np.mean(sle_arr)),
            rmse_log10=rmse_log10(est_arr, truths),
            mean_mae_beans=mae_beans(est_arr, truths),
            fallback_rate=float(np.mean(used_fb)),
            scene_estimates=est_arr,
            scene_sle=sle_arr,
        )
        if family == "1d":
            evaluated_1d.append(cand)
        elif family == "5d":
            evaluated_5d.append(cand)
        else:
            raise ValueError(f"Unsupported candidate family {family!r} for arm {arm_id!r}.")

    if not evaluated_1d or not evaluated_5d:
        raise ValueError("Both 1d and 5d evaluated candidate sets must be non-empty.")

    best_1d = min(evaluated_1d, key=lambda c: (c.mean_sle, c.temperatures[0]))
    best_5d = min(evaluated_5d, key=lambda c: (c.mean_sle, c.temperatures))

    b_hat = float(np.mean(np.log10(best_1d.scene_estimates / truths)))
    bc_estimates = np.asarray(apply_bias_correction(best_1d.scene_estimates, b_hat), dtype=np.float64)
    bc_sle = squared_log_error(bc_estimates, truths)

    return DevValFreezeResult(
        fallback_count=float(fallback_count),
        evaluated_1d=tuple(evaluated_1d),
        evaluated_5d=tuple(evaluated_5d),
        best_1d=best_1d,
        best_5d=best_5d,
        t_star_1d=best_1d.temperatures,
        t_star_5d=best_5d.temperatures,
        b_hat=b_hat,
        bias_corrected_1d_mean_sle=float(np.mean(bc_sle)),
        bias_corrected_1d_rmse=float(np.sqrt(np.mean(bc_sle))),
    )
