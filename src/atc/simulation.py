from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, beta
from scipy.optimize import brentq

from .config import (
    ROOT_SEED, REFERENCE_THRESHOLD, MAIN_THRESHOLD_GRID, MAIN_RHO,
    BASELINE_AUC,
)
from .metrics import metric_at_threshold, auc_safe
from .thresholds import select_threshold


@dataclass
class SimulationScenario:
    n: int
    ir: float
    delta_auc: float
    rho: float = MAIN_RHO
    auc_b: float = BASELINE_AUC
    objective: str = "composite"
    metric: str = "f1"
    grid_name: str = "main"
    score_structure: str = "equal_variance_normal"


def auc_to_d(auc):
    auc = float(auc)
    if not 0.5 < auc < 1.0:
        raise ValueError("AUC must lie in (0.5, 1).")
    return float(np.sqrt(2.0) * norm.ppf(auc))


def scenario_code(*parts):
    text = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=4).digest(), "little")


def rng_for(root_seed, *parts):
    ss = np.random.SeedSequence([int(root_seed), scenario_code(*parts)])
    return np.random.default_rng(ss)


def exact_binormal_posterior(score, d, prevalence):
    prior_logit = logit(prevalence)
    return expit(prior_logit + d * np.asarray(score) - 0.5 * d * d)


def heteroscedastic_posterior(score, d, prevalence, sigma1=1.5):
    s = np.asarray(score)
    f0 = norm.pdf(s, loc=0.0, scale=1.0)
    f1 = norm.pdf(s, loc=d, scale=sigma1)
    num = prevalence * f1
    den = num + (1.0 - prevalence) * f0
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def heteroscedastic_d_for_auc(target_auc, sigma1=1.5):
    """Mean separation chosen for the AUC of the Bayes posterior, not the raw score.

    With unequal variances the likelihood ratio is not a monotone function of the
    raw score, so the posterior-probability AUC is not Phi(d/sqrt(1+sigma1^2)).
    For the S2 setting, sigma1=1.5 and the posterior AUC is 0.80; the numerical
    solution is d~=1.50865.
    """
    if abs(target_auc - 0.80) < 1e-12 and abs(sigma1 - 1.5) < 1e-12:
        return 1.50865
    # Deterministic quasi-Monte-Carlo fallback using fixed normal quantiles.
    from scipy.optimize import brentq
    u = (np.arange(1, 200001, dtype=float) - 0.5) / 200000.0
    z0 = norm.ppf(u)
    # A fixed irrational permutation gives an independent-looking second marginal.
    idx = (np.arange(200000) * 104729) % 200000
    z1 = z0[idx]
    def auc_posterior(d):
        s0 = z0
        s1 = d + sigma1 * z1
        def llr(s):
            return -np.log(sigma1) - 0.5*((s-d)/sigma1)**2 + 0.5*s*s
        return float(np.mean(llr(s1) > llr(s0)))
    return float(brentq(lambda d: auc_posterior(d)-target_auc, 0.0, 5.0))


def beta_auc_from_c(c, prevalence):
    """AUC for the calibrated Beta construction used in Supplement S2."""
    from scipy.integrate import quad
    a = c * prevalence
    b = c * (1.0 - prevalence)
    integrand = lambda x: beta.pdf(x, a + 1.0, b) * beta.cdf(x, a, b + 1.0)
    return float(quad(integrand, 0.0, 1.0, epsabs=2e-9, epsrel=2e-9, limit=200)[0])


def beta_c_for_auc(target_auc, prevalence):
    """Concentration parameter c for calibrated Beta scores.

    The S2 concentration parameters are specified for AUC=0.80 at IR 2/5/10. A numerical
    fallback is provided for other settings.
    """
    ir = (1.0 - prevalence) / prevalence
    s2_parameters = {2.0: 3.000, 5.0: 4.633, 10.0: 7.588}
    for key, value in s2_parameters.items():
        if abs(target_auc - 0.80) < 1e-12 and abs(ir - key) < 1e-9:
            return value
    # Scan on log-c scale and select the largest sign-changing root, matching
    # the smooth branch used in the sensitivity analysis.
    grid = np.geomspace(0.05, 200.0, 160)
    vals = [beta_auc_from_c(c, prevalence) - target_auc for c in grid]
    brackets = []
    for lo, hi, flo, fhi in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if flo == 0 or flo * fhi < 0:
            brackets.append((lo, hi))
    if not brackets:
        raise RuntimeError(f"Could not solve Beta concentration for AUC={target_auc}, prevalence={prevalence}")
    lo, hi = brackets[-1]
    return float(brentq(lambda c: beta_auc_from_c(c, prevalence) - target_auc, lo, hi))

def _paired_normals(n, rho, rng):
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    return z1, rho * z1 + np.sqrt(max(1.0 - rho*rho, 0.0)) * z2


def _generate_equal_variance(y, auc_a, auc_b, rho, prevalence, rng):
    d_a = auc_to_d(auc_a)
    d_b = auc_to_d(auc_b)
    za, zb = _paired_normals(len(y), rho, rng)
    sa = za + d_a * y
    sb = zb + d_b * y
    pa = exact_binormal_posterior(sa, d_a, prevalence)
    pb = exact_binormal_posterior(sb, d_b, prevalence)
    return pa, pb


def _generate_heteroscedastic(y, auc_a, auc_b, rho, prevalence, rng, sigma1=1.5):
    da = heteroscedastic_d_for_auc(auc_a, sigma1)
    db = heteroscedastic_d_for_auc(auc_b, sigma1)
    za, zb = _paired_normals(len(y), rho, rng)
    scale = np.where(y == 1, sigma1, 1.0)
    sa = za * scale + da * y
    sb = zb * scale + db * y
    pa = heteroscedastic_posterior(sa, da, prevalence, sigma1)
    pb = heteroscedastic_posterior(sb, db, prevalence, sigma1)
    return pa, pb


def _generate_beta(y, auc_a, auc_b, rho, prevalence, rng):
    # Gaussian copula retains the paired conditional dependence. Marginals are
    # calibrated Beta scores: a=c*pi, b=c*(1-pi), with
    # S|Y=1~Beta(a+1,b), S|Y=0~Beta(a,b+1), hence P(Y=1|S=s)=s.
    za, zb = _paired_normals(len(y), rho, rng)
    ua = np.clip(norm.cdf(za), 1e-12, 1 - 1e-12)
    ub = np.clip(norm.cdf(zb), 1e-12, 1 - 1e-12)
    ca = beta_c_for_auc(auc_a, prevalence)
    cb = beta_c_for_auc(auc_b, prevalence)

    def draw(u, c):
        a = c * prevalence
        b = c * (1.0 - prevalence)
        pos = beta.ppf(u, a + 1.0, b)
        neg = beta.ppf(u, a, b + 1.0)
        return np.where(y == 1, pos, neg)

    # The generated score is already a calibrated posterior probability.
    return draw(ua, ca), draw(ub, cb)

def generate_probabilities(n, ir, auc_a, auc_b, rho, structure, rng):
    prevalence = 1.0 / (1.0 + float(ir))
    y = rng.binomial(1, prevalence, size=int(n)).astype(np.int8)
    if structure == "equal_variance_normal":
        pa, pb = _generate_equal_variance(y, auc_a, auc_b, rho, prevalence, rng)
    elif structure == "heteroscedastic_normal":
        pa, pb = _generate_heteroscedastic(y, auc_a, auc_b, rho, prevalence, rng)
    elif structure == "beta_copula":
        pa, pb = _generate_beta(y, auc_a, auc_b, rho, prevalence, rng)
    else:
        raise ValueError(f"Unknown score structure: {structure}")
    return y, pa, pb


def evaluate_replication(
    scenario: SimulationScenario,
    rep: int,
    root_seed=ROOT_SEED,
    grid=MAIN_THRESHOLD_GRID,
):
    auc_b = scenario.auc_b
    auc_a = auc_b + scenario.delta_auc
    rng = rng_for(
        root_seed, "sim", scenario.n, scenario.ir, scenario.delta_auc,
        scenario.rho, scenario.objective, scenario.metric,
        scenario.score_structure, rep,
    )
    y, pa, pb = generate_probabilities(
        scenario.n, scenario.ir, auc_a, auc_b, scenario.rho,
        scenario.score_structure, rng,
    )
    order = rng.permutation(scenario.n)
    split = scenario.n // 2
    iv = order[:split]
    it = order[split:]
    yv, yt = y[iv], y[it]
    pav, pat = pa[iv], pa[it]
    pbv, pbt = pb[iv], pb[it]

    tau_a, _ = select_threshold(yv, pav, grid=grid, objective=scenario.objective)
    tau_b, _ = select_threshold(yv, pbv, grid=grid, objective=scenario.objective)
    m_a_ref = metric_at_threshold(yt, pat, REFERENCE_THRESHOLD, scenario.metric)
    m_b_ref = metric_at_threshold(yt, pbt, REFERENCE_THRESHOLD, scenario.metric)
    m_a_tuned = metric_at_threshold(yt, pat, tau_a, scenario.metric)
    m_b_tuned = metric_at_threshold(yt, pbt, tau_b, scenario.metric)
    g_ref = m_a_ref - m_b_ref
    g_sym = m_a_tuned - m_b_tuned
    g_asym = m_a_tuned - m_b_ref
    i_m = g_asym - g_sym
    identity_rhs = m_b_tuned - m_b_ref
    return {
        "rep": rep,
        "n": scenario.n,
        "ir": scenario.ir,
        "delta_auc": scenario.delta_auc,
        "auc_a_pop": auc_a,
        "auc_b_pop": auc_b,
        "rho": scenario.rho,
        "objective": scenario.objective,
        "metric": scenario.metric,
        "score_structure": scenario.score_structure,
        "tau_a": tau_a,
        "tau_b": tau_b,
        "m_a_ref": m_a_ref,
        "m_b_ref": m_b_ref,
        "m_a_tuned": m_a_tuned,
        "m_b_tuned": m_b_tuned,
        "g_ref": g_ref,
        "g_sym": g_sym,
        "g_asym": g_asym,
        "i_m": i_m,
        "identity_rhs": identity_rhs,
        "identity_error": i_m - identity_rhs,
        "auc_a_test": auc_safe(yt, pat),
        "auc_b_test": auc_safe(yt, pbt),
    }


def run_scenario(scenario, reps=500, root_seed=ROOT_SEED, grid=MAIN_THRESHOLD_GRID):
    rows = [evaluate_replication(scenario, r, root_seed=root_seed, grid=grid) for r in range(reps)]
    return pd.DataFrame(rows)


def summarize_replicates(df):
    nrep = len(df)
    mean_i = df.i_m.mean()
    sd_i = df.i_m.std(ddof=1)
    mcse_i = sd_i / np.sqrt(nrep)
    out = {
        "reps": nrep,
        "mean_g_ref": df.g_ref.mean(),
        "mean_g_sym": df.g_sym.mean(),
        "mean_g_asym": df.g_asym.mean(),
        "mean_i_m": mean_i,
        "sd_i_m": sd_i,
        "mcse_i_m": mcse_i,
        "mean_i_f1": mean_i,
        "sd_i_f1": sd_i,
        "mcse_i_f1": mcse_i,
        "p_g_asym_gt_0": (df.g_asym > 0).mean(),
        "mean_tau_a": df.tau_a.mean(),
        "mean_tau_b": df.tau_b.mean(),
        "max_abs_identity_error": df.identity_error.abs().max(),
    }
    return out
