"""Statistics for A/B tests, written with only the standard library and NumPy.

No SciPy on purpose: the app also runs in the browser (Pyodide), where every extra package adds load time.
Every function here is checked against SciPy and textbook values in tests/.

Method choices (and why):
  * Conversion tests use the unpooled (Wald) standard error for BOTH the z-test and the confidence interval,
    so "significant" and "interval excludes zero" can never disagree on screen. The relative-lift range is Fieller's
    interval from inverting that same test, so it can't contradict the verdict either, and unlike "difference / control
    rate" it keeps its coverage for big lifts (checked in tests/test_calibration.py). A log-ratio (delta method)
    interval was rejected because it can disagree with the test near the boundary.
  * The normal approximation needs enough data: a comparison is only marked `reliable` when every arm has at least
    10 conversions and 10 non-conversions. Unreliable comparisons are never called winners or losers.
  * With more than one challenger, p-values and intervals are Bonferroni-adjusted (alpha / m) for the same reason.
  * Sample sizes use the matching formula n = (z_{1-a/2} + z_{1-b})^2 (p1 q1 + p2 q2) / delta^2, so planned power
    is the power of the test the app actually runs (verified by simulation in tests/test_calibration.py).
  * Revenue-type metrics use Welch's t-test (no equal-variance assumption).
  * Sample ratio mismatch (SRM) uses a chi-square goodness-of-fit test, flagged at p < 0.001 (industry convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SRM_THRESHOLD = 0.001
MIN_CELL = 10   # conversions AND non-conversions needed per arm for the normal approximation


# ======================================================================= distributions
def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation + one Halley step, ~1e-15)."""
    if not 0.0 < p < 1.0:
        if p == 0.0:
            return -math.inf
        if p == 1.0:
            return math.inf
        raise ValueError("p must be in [0, 1]")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= hi:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # one Halley refinement step
    e = norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > tiny else tiny)
        c = 1 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_sf(t: float, df: float) -> float:
    """Upper tail P(T > t) of Student's t."""
    if math.isinf(df):
        return norm_sf(t)
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2, 0.5, x)
    return tail if t > 0 else 1 - tail


def t_ppf(p: float, df: float) -> float:
    """Inverse Student's t CDF by bisection on t_sf (robust for any df > 0)."""
    if math.isinf(df) or df > 1e7:
        return norm_ppf(p)
    if p == 0.5:
        return 0.0
    lo, hi = -1.0, 1.0
    while 1 - t_sf(lo, df) > p:
        lo *= 2
    while 1 - t_sf(hi, df) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - t_sf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, abs(mid)):
            break
    return (lo + hi) / 2


def _gammainc_lower_series(a: float, x: float) -> float:
    term = total = 1.0 / a
    ap = a
    for _ in range(10000):
        ap += 1
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 3e-16:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gammainc_upper_cf(a: float, x: float) -> float:
    tiny = 1e-300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) < 3e-16:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x: float, k: int) -> float:
    """Upper tail of the chi-square distribution with k degrees of freedom."""
    if x <= 0:
        return 1.0
    a, half = k / 2, x / 2
    if half < a + 1:
        return 1 - _gammainc_lower_series(a, half)
    return _gammainc_upper_cf(a, half)


# ======================================================================= helpers
def bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    return [min(1.0, p * m) for p in p_values]


@dataclass
class Variant:
    name: str
    visitors: int
    conversions: int

    @property
    def rate(self) -> float:
        return self.conversions / self.visitors if self.visitors else 0.0


def validate(variants: list[Variant]) -> None:
    if len(variants) < 2:
        raise ValueError("Add at least two variants (a control and one challenger).")
    if len(variants) > 3:
        raise ValueError("Lift Lab compares up to 3 variants (a control and two challengers).")
    names = [v.name for v in variants]
    if len(set(names)) != len(names):
        raise ValueError("Each variant needs a unique name.")
    for v in variants:
        if not str(v.name).strip():
            raise ValueError("Every variant needs a name.")
        if v.visitors <= 0:
            raise ValueError(f"{v.name}: visitors must be more than 0.")
        if v.conversions < 0:
            raise ValueError(f"{v.name}: conversions can't be negative.")
        if v.conversions > v.visitors:
            raise ValueError(f"{v.name}: conversions ({v.conversions:,}) can't exceed visitors ({v.visitors:,}).")


# ======================================================================= frequentist conversion test
@dataclass
class Comparison:
    name: str
    rate: float
    control_rate: float
    diff: float                 # absolute difference in rate (challenger - control)
    rel_lift: float | None      # relative lift (None if control rate is 0)
    ci_diff: tuple[float, float]
    ci_rel: tuple[float, float] | None
    z: float
    p_value: float              # raw two-sided p
    p_adjusted: float           # Bonferroni-adjusted
    significant: bool
    ci_level: float             # e.g. 0.95, or 0.975 with two challengers
    reliable: bool = True       # enough conversions and non-conversions in both arms


def fieller_relative(p1: float, p2: float, n1: int, n2: int, z: float) -> tuple[float, float] | None:
    """Fieller interval for the relative lift p2/p1 - 1, built by inverting the same unpooled Wald test.

    r is inside the interval when (p2 - r p1)^2 <= z^2 (v2 + r^2 v1). At r = 1 this is exactly the significance
    test, so 'range excludes 0%' and 'significant' always agree. Returns None when the control's rate is too
    uncertain for a bounded interval (p1^2 <= z^2 v1), which can't happen once the control has 10+ conversions.
    """
    v1, v2 = p1 * (1 - p1) / n1, p2 * (1 - p2) / n2
    a = p1 * p1 - z * z * v1
    if p1 <= 0 or a <= 0:
        return None
    b = p1 * p2
    c = p2 * p2 - z * z * v2
    disc = b * b - a * c
    if disc < 0:
        return None
    root = math.sqrt(disc)
    return ((b - root) / a - 1, (b + root) / a - 1)


def _enough(v: Variant) -> bool:
    return min(v.conversions, v.visitors - v.conversions) >= MIN_CELL


def compare_conversions(variants: list[Variant], alpha: float = 0.05, control: int = 0) -> list[Comparison]:
    """Each challenger vs the control with an unpooled z-test, Bonferroni-adjusted across challengers."""
    validate(variants)
    ctrl = variants[control]
    challengers = [v for i, v in enumerate(variants) if i != control]
    m = len(challengers)
    a_adj = alpha / m
    z_crit = norm_ppf(1 - a_adj / 2)
    raw = []
    for v in challengers:
        p1, p2 = ctrl.rate, v.rate
        se = math.sqrt(p1 * (1 - p1) / ctrl.visitors + p2 * (1 - p2) / v.visitors)
        diff = p2 - p1
        if se == 0:
            z, p = 0.0, 1.0 if diff == 0 else 0.0
        else:
            z = diff / se
            p = 2 * norm_sf(abs(z))
        ci = (diff - z_crit * se, diff + z_crit * se)
        rel = diff / p1 if p1 > 0 else None
        ci_rel = fieller_relative(p1, p2, ctrl.visitors, v.visitors, z_crit)
        raw.append((v, p1, p2, diff, rel, ci, ci_rel, z, p, _enough(ctrl) and _enough(v)))
    adj = bonferroni([r[8] for r in raw])
    out = []
    for (v, p1, p2, diff, rel, ci, ci_rel, z, p, ok), pa in zip(raw, adj):
        out.append(Comparison(v.name, p2, p1, diff, rel, ci, ci_rel, z, p, pa, pa < alpha, 1 - a_adj, ok))
    return out


# ======================================================================= Bayesian view
@dataclass
class BayesResult:
    prob_best: dict[str, float]
    prob_beats_control: dict[str, float]
    expected_loss: dict[str, float]     # expected conversion-rate loss if you ship this variant
    lift_interval: dict[str, tuple[float, float]]  # 95% credible interval of relative lift vs control


def bayes_conversions(variants: list[Variant], control: int = 0, draws: int = 200_000, seed: int = 7) -> BayesResult:
    """Beta(1, 1) priors; Monte Carlo over the posteriors (seeded, so results are repeatable)."""
    validate(variants)
    rng = np.random.default_rng(seed)
    samples = np.column_stack([rng.beta(1 + v.conversions, 1 + v.visitors - v.conversions, draws) for v in variants])
    best = samples.max(axis=1)
    winner = samples.argmax(axis=1)
    names = [v.name for v in variants]
    ctrl = samples[:, control]
    prob_best = {n: float((winner == i).mean()) for i, n in enumerate(names)}
    loss = {n: float((best - samples[:, i]).mean()) for i, n in enumerate(names)}
    beats, lift_ci = {}, {}
    for i, n in enumerate(names):
        if i == control:
            continue
        beats[n] = float((samples[:, i] > ctrl).mean())
        lift = samples[:, i] / ctrl - 1
        lift_ci[n] = (float(np.quantile(lift, 0.025)), float(np.quantile(lift, 0.975)))
    return BayesResult(prob_best, beats, loss, lift_ci)


def beta_pdf(x: np.ndarray, a: float, b: float) -> np.ndarray:
    x = np.clip(x, 1e-12, 1 - 1e-12)
    logc = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(logc + (a - 1) * np.log(x) + (b - 1) * np.log1p(-x))


# ======================================================================= SRM
@dataclass
class SRMResult:
    chi2: float
    p_value: float
    mismatch: bool
    expected: list[float]


def srm_check(visitors: list[int], split: list[float] | None = None) -> SRMResult:
    """Is the traffic split what you planned? A tiny p-value means the experiment setup is broken."""
    k = len(visitors)
    split = split or [1 / k] * k
    s = sum(split)
    split = [w / s for w in split]
    total = sum(visitors)
    expected = [total * w for w in split]
    stat = sum((o - e) ** 2 / e for o, e in zip(visitors, expected))
    p = chi2_sf(stat, k - 1)
    return SRMResult(stat, p, p < SRM_THRESHOLD, expected)


# ======================================================================= planning
def _target_rate(baseline: float, mde: float, relative: bool) -> float:
    p2 = baseline * (1 + mde) if relative else baseline + mde
    if not 0 < baseline < 1:
        raise ValueError("Baseline conversion rate must be between 0% and 100%.")
    if mde <= 0:
        raise ValueError("The minimum detectable effect must be more than 0.")
    if not 0 < p2 < 1:
        raise ValueError("Baseline plus the effect must stay below 100%.")
    return p2


def sample_size(baseline: float, mde: float, relative: bool = True, alpha: float = 0.05, power: float = 0.8,
                variants: int = 2) -> int:
    """Visitors needed PER VARIANT for a two-sided test (Bonferroni-adjusted for >1 challenger)."""
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("Significance and power must be between 0 and 1.")
    p1 = baseline
    p2 = _target_rate(baseline, mde, relative)
    a_adj = alpha / max(variants - 1, 1)
    z = norm_ppf(1 - a_adj / 2) + norm_ppf(power)
    return math.ceil(z * z * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)


def power_at(n: int, baseline: float, mde: float, relative: bool = True, alpha: float = 0.05,
             variants: int = 2) -> float:
    """Power of the app's test with n visitors per variant (both tails counted)."""
    p1 = baseline
    p2 = _target_rate(baseline, mde, relative)
    a_adj = alpha / max(variants - 1, 1)
    z_a = norm_ppf(1 - a_adj / 2)
    se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
    shift = abs(p2 - p1) / se
    return norm_cdf(shift - z_a) + norm_cdf(-shift - z_a)


def detectable_effect(n: int, baseline: float, alpha: float = 0.05, power: float = 0.8, variants: int = 2) -> float:
    """Smallest RELATIVE lift detectable with n visitors per variant at the given power."""
    lo, hi = 1e-6, (1 / baseline - 1) * 0.999
    if power_at(n, baseline, hi, True, alpha, variants) < power:
        return math.inf
    for _ in range(200):
        mid = (lo + hi) / 2
        if power_at(n, baseline, mid, True, alpha, variants) < power:
            lo = mid
        else:
            hi = mid
    return hi


def test_duration_days(n_per_variant: int, variants: int, daily_visitors: int, traffic_share: float = 1.0) -> int:
    if daily_visitors <= 0 or not 0 < traffic_share <= 1:
        raise ValueError("Daily visitors must be positive and the traffic share between 1% and 100%.")
    return math.ceil(n_per_variant * variants / (daily_visitors * traffic_share))


# ======================================================================= continuous metrics
@dataclass
class WelchResult:
    name: str
    mean: float
    control_mean: float
    diff: float
    rel_lift: float | None
    ci_diff: tuple[float, float]
    t: float
    df: float
    p_value: float
    p_adjusted: float
    significant: bool
    ci_level: float


@dataclass
class Summary:
    name: str
    n: int
    mean: float
    sd: float


def summarize(name: str, values) -> Summary:
    x = np.asarray(values, dtype=float)
    return Summary(name, int(x.size), float(x.mean()) if x.size else 0.0, float(x.std(ddof=1)) if x.size > 1 else 0.0)


def compare_means(groups: list[Summary], alpha: float = 0.05, control: int = 0) -> list[WelchResult]:
    """Welch's t-test for each challenger vs control, Bonferroni-adjusted."""
    if len(groups) < 2:
        raise ValueError("Need at least two groups.")
    for g in groups:
        if g.n < 2:
            raise ValueError(f"{g.name}: need at least 2 observations.")
    ctrl = groups[control]
    challengers = [g for i, g in enumerate(groups) if i != control]
    m = len(challengers)
    a_adj = alpha / m
    raw = []
    for g in challengers:
        v1, v2 = ctrl.sd ** 2 / ctrl.n, g.sd ** 2 / g.n
        se = math.sqrt(v1 + v2)
        diff = g.mean - ctrl.mean
        if se == 0:
            raw.append((g, diff, (diff, diff), 0.0, math.inf, 1.0 if diff == 0 else 0.0))
            continue
        df = (v1 + v2) ** 2 / (v1 ** 2 / (ctrl.n - 1) + v2 ** 2 / (g.n - 1))
        t = diff / se
        p = 2 * t_sf(abs(t), df)
        tc = t_ppf(1 - a_adj / 2, df)
        raw.append((g, diff, (diff - tc * se, diff + tc * se), t, df, p))
    adj = bonferroni([r[-1] for r in raw])
    return [WelchResult(g.name, g.mean, ctrl.mean, diff, diff / ctrl.mean if ctrl.mean else None, ci, t, df, p, pa,
                        pa < alpha, 1 - a_adj)
            for (g, diff, ci, t, df, p), pa in zip(raw, adj)]


# ======================================================================= peeking simulation
@dataclass
class PeekingResult:
    false_positive_peeking: float   # share of A/A tests that EVER looked significant
    false_positive_once: float      # share significant at the single planned final look
    first_false_alarm_day: np.ndarray  # day each false alarm first appeared (for a histogram)
    example_paths: np.ndarray       # p-value paths for a handful of simulated tests (rows = tests)


def simulate_peeking(baseline: float, daily_per_variant: int, days: int, sims: int = 2000, alpha: float = 0.05,
                     seed: int = 11, n_paths: int = 24) -> PeekingResult:
    """Run many A/A tests (no real difference) and check them every day."""
    if not 0 < baseline < 1 or daily_per_variant < 1 or days < 2 or sims < 10:
        raise ValueError("Check the simulation settings.")
    rng = np.random.default_rng(seed)
    a = rng.binomial(daily_per_variant, baseline, size=(sims, days)).cumsum(axis=1)
    b = rng.binomial(daily_per_variant, baseline, size=(sims, days)).cumsum(axis=1)
    n = daily_per_variant * np.arange(1, days + 1)
    pa, pb = a / n, b / n
    se = np.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pb - pa) / se, 0.0)
    p = np.vectorize(lambda v: 2 * norm_sf(abs(v)))(z)
    sig = p < alpha
    ever = sig.any(axis=1)
    first = np.argmax(sig, axis=1)[ever] + 1
    return PeekingResult(float(ever.mean()), float(sig[:, -1].mean()), first, p[:n_paths])
