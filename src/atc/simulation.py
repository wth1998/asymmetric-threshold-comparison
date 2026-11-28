"""Paired validation/test Monte Carlo experiments for threshold-dependent gaps."""
from dataclasses import dataclass, asdict
from functools import lru_cache
from hashlib import blake2b

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaincinv, expit, logit, ndtr, ndtri

from .config import (
    MAIN_THRESHOLD_GRID,
    EXPANDED_THRESHOLD_GRID,
    REFERENCE_THRESHOLD,
    ROOT_SEED,
)
from .metrics import metric_at_threshold
from .thresholds import select_threshold


@dataclass(frozen=True)
class Scenario:
    study: str
    ir: int
    reps: int = 500
    n_v: int = 2500
    n_t: int = 2500
    delta_auc: float = 0.0
    auc_b: float = 0.80
    rho: float = 0.70
    family: str = "binormal"
    shift: float = 0.0
    reference: float = REFERENCE_THRESHOLD
    objective: str = "f1"
    metric: str = "f1"
    grid: str = "main"


def scenarios():
    for ir in (1, 2, 5, 10, 20):
        for delta in (0.0, 0.02, 0.05):
            yield Scenario("core", ir, reps=1000, delta_auc=delta)
    for ir in (2, 5, 10):
        for n in (1000, 1500, 3000, 5000, 10000):
            yield Scenario("total_size", ir, n_v=n // 2, n_t=n // 2, delta_auc=0.02)
    for n_v, n_t in [(2500, t) for t in (500, 1000, 2500, 5000)] + [
        (v, 2500) for v in (500, 1000, 5000)
    ]:
        yield Scenario(
            "split_size",
            10,
            reps=600 if n_v == n_t else 300,
            n_v=n_v,
            n_t=n_t,
            delta_auc=0.02,
        )
    for ir in (5, 10):
        for auc in (0.70, 0.80, 0.90):
            yield Scenario("baseline_auc", ir, reps=300, auc_b=auc)
        for rho in (0.30, 0.70, 0.90):
            yield Scenario("correlation", ir, delta_auc=0.02, rho=rho)
        for shift in (-0.75, 0.0, 0.75):
            yield Scenario("calibration", ir, shift=shift)
        for ref in (0.10, 0.30, 0.50, 0.70, 0.90):
            yield Scenario("reference", ir, reference=ref)
    for ir in (2, 5, 10):
        for family in ("heteroscedastic", "beta_copula"):
            yield Scenario("score_family", ir, family=family)
        for obj, metric in [
            ("composite", "f1"),
            ("f1", "f1"),
            ("gmean", "f1"),
            ("gmean", "gmean"),
        ]:
            yield Scenario("objective", ir, objective=obj, metric=metric)
    for ir in (2, 5, 10, 20):
        yield Scenario("threshold_distribution", ir)
    for n in (1500, 5000):
        for grid in ("main", "expanded"):
            yield Scenario(
                "boundary", 20, n_v=n // 2, n_t=n // 2, objective="composite", grid=grid
            )


@lru_cache(maxsize=None)
def heteroscedastic_separation(auc, sigma=1.5):
    """Solve for the AUC of the log likelihood ratio under unequal variances."""

    def posterior_auc(d):
        vertex = -d / (sigma**2 - 1)

        def integrand(z):
            radius = abs(d + sigma * z - vertex)
            return (
                np.exp(-0.5 * z * z)
                / np.sqrt(2 * np.pi)
                * (ndtr(vertex + radius) - ndtr(vertex - radius))
            )

        return quad(integrand, -12, 12, points=[(vertex - d) / sigma])[0]

    return brentq(lambda d: posterior_auc(d) - auc, 0, 3)


def probabilities(z, y, prevalence, auc, scenario):
    if scenario.family == "beta_copula":
        # Calibrated conditional beta marginals, with the concentrations reported in S2.
        c = {2: 3.000, 5: 4.633, 10: 7.588}[scenario.ir]
        a, b = c * prevalence, c * (1 - prevalence)
        return betaincinv(a + y, b + 1 - y, ndtr(z))
    if scenario.family == "heteroscedastic":
        sigma = 1.5
        d = heteroscedastic_separation(auc, sigma)
        s = z * np.where(y, sigma, 1.0) + d * y
        llr = -np.log(sigma) + 0.5 * (s * s - ((s - d) / sigma) ** 2)
    else:
        d = np.sqrt(2) * ndtri(auc)
        s = z + d * y
        llr = d * s - 0.5 * d * d
    return expit(logit(prevalence) + llr + scenario.shift)


def simulate(scenario, root_seed=ROOT_SEED):
    s = scenario
    # Within each study and size, settings use common labels, score innovations and split.
    # In particular Model B is identical across core AUC differences and S4 cutoffs.
    key = f"{s.study}|{s.ir}|{s.n_v}|{s.n_t}".encode()
    stream = int.from_bytes(blake2b(key, digest_size=4).digest(), "little")
    prevalence = 1 / (1 + s.ir)
    grid = MAIN_THRESHOLD_GRID if s.grid == "main" else EXPANDED_THRESHOLD_GRID
    rows = []
    n = s.n_v + s.n_t
    for rep in range(s.reps):
        rng = np.random.default_rng(np.random.SeedSequence([root_seed, stream, rep]))
        y = rng.binomial(1, prevalence, n).astype(np.int8)
        z_a = rng.standard_normal(n)
        z_b = s.rho * z_a + np.sqrt(1 - s.rho**2) * rng.standard_normal(n)
        # The independent observations are drawn in validation-then-test order.
        yv, yt = y[: s.n_v], y[s.n_v :]
        scores = []
        taus = []
        for z, auc in [(z_a, s.auc_b + s.delta_auc), (z_b, s.auc_b)]:
            p = probabilities(z, y, prevalence, auc, s)
            tau, _ = select_threshold(yv, p[: s.n_v], grid, s.objective)
            taus.append(tau)
            scores.extend(
                metric_at_threshold(yt, p[s.n_v :], t, s.metric)
                for t in (s.reference, tau)
            )
        a0, a1, b0, b1 = scores
        rows.append((rep, a0 - b0, a1 - b1, a1 - b0, a0 - b1, a1 - a0, b1 - b0, *taus))
    return pd.DataFrame(
        rows, columns=["rep", "G00", "G11", "G10", "G01", "JA", "JB", "tau_A", "tau_B"]
    )


def summarize(s, frame):
    out = asdict(s)
    for name in ("G00", "G11", "G10", "G01", "JA", "JB"):
        v = frame[name]
        out[name] = v.mean()
        out[f"{name}_sd"] = v.std(ddof=1)
        out[f"{name}_mcse"] = out[f"{name}_sd"] / np.sqrt(len(frame))
    grid = MAIN_THRESHOLD_GRID if s.grid == "main" else EXPANDED_THRESHOLD_GRID
    for name in ("tau_A", "tau_B"):
        v = frame[name]
        out[f"{name}_q25"], out[f"{name}_median"], out[f"{name}_q75"] = np.quantile(
            v, [0.25, 0.5, 0.75]
        )
        out[f"{name}_lower_hits"] = int((v == grid[0]).sum())
        out[f"{name}_upper_hits"] = int((v == grid[-1]).sum())
    return out
