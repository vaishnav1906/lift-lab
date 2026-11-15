"""Exact checks: our hand-written statistics vs SciPy and vs hand-worked textbook numbers."""
import math

import numpy as np
import pytest

import stats_engine as se
from stats_engine import Variant

st = pytest.importorskip("scipy.stats")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# ---------------------------------------------------------------- distributions
@pytest.mark.parametrize("p", [1e-12, 1e-6, 0.001, 0.02425, 0.3, 0.5, 0.8, 0.975, 0.999, 1 - 1e-9])
def test_norm_ppf_matches_scipy(p):
    assert rel(se.norm_ppf(p), st.norm.ppf(p)) < 1e-9 or abs(se.norm_ppf(p)) < 1e-12


@pytest.mark.parametrize("df", [1, 2, 3.7, 5, 10, 30, 121.4, 1000, 1e6])
def test_t_distribution_matches_scipy(df):
    for t in [-40, -5, -2, -0.3, 0.4, 1.96, 3, 8, 60]:
        assert rel(se.t_sf(t, df), st.t.sf(t, df)) < 1e-8
    for p in [0.0005, 0.025, 0.3, 0.8, 0.975, 0.9995]:
        assert rel(se.t_ppf(p, df), st.t.ppf(p, df)) < 1e-8


@pytest.mark.parametrize("k", [1, 2, 3, 5, 10, 50])
def test_chi2_matches_scipy(k):
    for x in [0.001, 0.5, 1, 3.84, 10, 40, 200]:
        assert rel(se.chi2_sf(x, k), st.chi2.sf(x, k)) < 1e-10


def test_betainc_matches_scipy():
    for a, b in [(1, 1), (0.5, 3), (50, 40), (2000, 30000), (1.5, 0.5)]:
        for x in [0.001, 0.1, 0.5, 0.9, 0.999]:
            assert rel(se.betainc(a, b, x), st.beta.cdf(x, a, b)) < 1e-10


def test_beta_pdf_matches_scipy():
    xs = np.linspace(0.01, 0.2, 50)
    assert np.allclose(se.beta_pdf(xs, 60, 1400), st.beta.pdf(xs, 60, 1400), rtol=1e-9)


# ---------------------------------------------------------------- conversion test, worked by hand
def test_two_variant_by_hand():
    # A: 100/1000 = 10%, B: 130/1000 = 13%
    c = se.compare_conversions([Variant("A", 1000, 100), Variant("B", 1000, 130)])[0]
    se_hand = math.sqrt(0.10 * 0.90 / 1000 + 0.13 * 0.87 / 1000)        # 0.014251...
    z_hand = 0.03 / se_hand                                             # 2.1051
    assert c.diff == pytest.approx(0.03)
    assert c.rel_lift == pytest.approx(0.30)
    assert c.z == pytest.approx(z_hand)
    assert c.p_value == pytest.approx(2 * st.norm.sf(z_hand))           # 0.0353
    assert c.ci_diff[0] == pytest.approx(0.03 - st.norm.ppf(0.975) * se_hand)
    assert c.significant and c.ci_level == pytest.approx(0.95)


def test_bonferroni_with_two_challengers():
    vs = [Variant("A", 5000, 250), Variant("B", 5000, 300), Variant("C", 5000, 260)]
    single = [se.compare_conversions([vs[0], v])[0] for v in vs[1:]]
    both = se.compare_conversions(vs)
    for s1, b in zip(single, both):
        assert b.p_adjusted == pytest.approx(min(1, 2 * s1.p_value))
        assert b.ci_level == pytest.approx(0.975)
        assert (b.ci_diff[1] - b.ci_diff[0]) > (s1.ci_diff[1] - s1.ci_diff[0])  # wider interval


def test_choosing_a_different_control_flips_the_comparison():
    a, b = Variant("A", 4000, 200), Variant("B", 4100, 240)
    ab = se.compare_conversions([a, b], control=0)[0]
    ba = se.compare_conversions([a, b], control=1)[0]
    assert ab.diff == pytest.approx(-ba.diff)
    assert ab.p_value == pytest.approx(ba.p_value)


@pytest.mark.parametrize("seed", range(5))
def test_significant_iff_interval_excludes_zero(seed):
    rng = np.random.default_rng(seed)
    for _ in range(300):
        k = int(rng.integers(2, 4))
        vs = [Variant(f"V{i}", int(n), int(rng.binomial(n, p)))
              for i, (n, p) in enumerate(zip(rng.integers(50, 20000, k), rng.uniform(0.005, 0.5, k)))]
        for c in se.compare_conversions(vs, alpha=float(rng.choice([0.01, 0.05, 0.1]))):
            excludes = c.ci_diff[0] > 0 or c.ci_diff[1] < 0
            assert c.significant == excludes
            assert c.ci_diff[0] <= c.diff <= c.ci_diff[1]
            assert 0 <= c.p_value <= 1 and c.p_value <= c.p_adjusted <= 1


def test_edge_cases():
    zero = se.compare_conversions([Variant("A", 500, 0), Variant("B", 500, 0)])[0]
    assert zero.p_value == 1 and not zero.significant and zero.rel_lift is None
    full = se.compare_conversions([Variant("A", 50, 50), Variant("B", 60, 60)])[0]
    assert full.p_value == 1 and not full.significant
    ctrl0 = se.compare_conversions([Variant("A", 1000, 0), Variant("B", 1000, 12)])[0]
    assert ctrl0.rel_lift is None and ctrl0.ci_rel is None and ctrl0.diff == pytest.approx(0.012)


@pytest.mark.parametrize("bad, msg", [
    ([Variant("A", 100, 5)], "at least two"),
    ([Variant("A", 100, 5)] * 2, "unique"),
    ([Variant("A", 100, 5), Variant("B", 0, 0)], "more than 0"),
    ([Variant("A", 100, 5), Variant("B", 100, 101)], "can't exceed"),
    ([Variant("A", 100, 5), Variant("B", 100, -1)], "negative"),
    ([Variant(n, 100, 5) for n in "ABCD"], "up to 3"),
])
def test_validation_messages(bad, msg):
    with pytest.raises(ValueError, match=msg):
        se.compare_conversions(bad)


# ---------------------------------------------------------------- Bayesian
def _prob_b_beats_a_numeric(a, b):
    """P(p_B > p_A) = ∫ F_A(x) f_B(x) dx, integrated numerically with SciPy's Beta distribution."""
    x = np.linspace(0, 1, 200001)
    fa = st.beta.cdf(x, 1 + a.conversions, 1 + a.visitors - a.conversions)
    fb = st.beta.pdf(x, 1 + b.conversions, 1 + b.visitors - b.conversions)
    return float(np.trapezoid(fa * fb, x))


def test_bayes_matches_numeric_integration():
    a, b = Variant("A", 3000, 120), Variant("B", 3000, 150)
    res = se.bayes_conversions([a, b])
    exact = _prob_b_beats_a_numeric(a, b)
    assert res.prob_beats_control["B"] == pytest.approx(exact, abs=0.004)  # MC error ~0.001
    assert sum(res.prob_best.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in res.expected_loss.values())
    assert res.expected_loss["B"] < res.expected_loss["A"]


def test_bayes_identical_variants_split_evenly_and_is_repeatable():
    vs = [Variant("A", 5000, 200), Variant("B", 5000, 200), Variant("C", 5000, 200)]
    r1, r2 = se.bayes_conversions(vs), se.bayes_conversions(vs)
    assert r1.prob_best == r2.prob_best
    for p in r1.prob_best.values():
        assert p == pytest.approx(1 / 3, abs=0.01)


# ---------------------------------------------------------------- SRM
def test_srm_matches_scipy_and_flags_broken_splits():
    obs = [10_000, 10_600]
    r = se.srm_check(obs)
    assert r.p_value == pytest.approx(st.chisquare(obs).pvalue, rel=1e-9)
    assert r.mismatch                                  # p ≈ 3e-5: a broken split
    assert not se.srm_check([10_000, 10_400]).mismatch  # p ≈ 0.005: suspicious but below the 0.001 alarm
    assert not se.srm_check([10_000, 10_050]).mismatch
    custom = se.srm_check([9_000, 1_000], [90, 10])
    assert custom.p_value == pytest.approx(1.0) and not custom.mismatch


# ---------------------------------------------------------------- planning
def test_sample_size_formula_and_monotonicity():
    p1, p2 = 0.05, 0.055
    z = st.norm.ppf(0.975) + st.norm.ppf(0.8)
    assert se.sample_size(0.05, 0.10) == math.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2)
    assert se.sample_size(0.05, 0.005, relative=False) == se.sample_size(0.05, 0.10)
    sizes = [se.sample_size(0.05, m) for m in (0.05, 0.1, 0.2, 0.4)]
    assert sizes == sorted(sizes, reverse=True)
    assert se.sample_size(0.05, 0.1, power=0.9) > se.sample_size(0.05, 0.1)
    assert se.sample_size(0.05, 0.1, variants=3) > se.sample_size(0.05, 0.1)


@pytest.mark.parametrize("base, mde, k", [(0.02, 0.1, 2), (0.05, 0.2, 3), (0.3, 0.05, 2)])
def test_power_detectable_effect_and_sample_size_agree(base, mde, k):
    n = se.sample_size(base, mde, variants=k)
    assert se.power_at(n, base, mde, variants=k) >= 0.8
    assert se.power_at(n - 1, base, mde, variants=k) < 0.8 + 1e-4
    assert se.detectable_effect(n, base, variants=k) == pytest.approx(mde, rel=2e-3)


def test_planning_errors_and_duration():
    with pytest.raises(ValueError):
        se.sample_size(0.5, 1.5)        # target above 100%
    with pytest.raises(ValueError):
        se.sample_size(0.0, 0.1)
    assert se.test_duration_days(10_000, 2, 1_000) == 20
    assert se.test_duration_days(10_000, 2, 1_000, 0.5) == 40


# ---------------------------------------------------------------- Welch
def test_welch_matches_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.lognormal(3, 0.8, 400), rng.lognormal(3.1, 1.1, 650)
    r = se.compare_means([se.summarize("A", a), se.summarize("B", b)])[0]
    ref = st.ttest_ind(b, a, equal_var=False)
    assert r.t == pytest.approx(ref.statistic, rel=1e-9)
    assert r.p_value == pytest.approx(ref.pvalue, rel=1e-7)
    v1, v2 = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (v1 + v2) ** 2 / (v1 ** 2 / (a.size - 1) + v2 ** 2 / (b.size - 1))
    half = st.t.ppf(0.975, df) * math.sqrt(v1 + v2)
    assert r.ci_diff[1] - r.ci_diff[0] == pytest.approx(2 * half, rel=1e-7)


def test_welch_needs_two_observations():
    with pytest.raises(ValueError):
        se.compare_means([se.summarize("A", [1.0]), se.summarize("B", [1.0, 2.0])])
