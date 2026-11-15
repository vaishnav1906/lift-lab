"""Monte Carlo calibration: does the app's maths behave as advertised over thousands of simulated tests?

Tolerances are 3.5 standard errors of the simulated rate, so a correct method fails < 0.1% of the time.
All simulations are seeded, so the suite is deterministic.
"""
import math

import numpy as np
import pytest

import stats_engine as se
from stats_engine import Variant

SIMS = 4000


def band(p, n=SIMS, k=3.5):
    return k * math.sqrt(p * (1 - p) / n)


def run(n, rates, sims=SIMS, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sims):
        vs = [Variant(chr(65 + i), n, int(rng.binomial(n, p))) for i, p in enumerate(rates)]
        out.append(se.compare_conversions(vs, alpha))
    return out


@pytest.mark.parametrize("n, p", [(2000, 0.05), (20000, 0.03), (800, 0.2)])
def test_false_positive_rate_matches_alpha(n, p):
    """A/A tests: about 5% should look significant at 95% confidence."""
    fpr = np.mean([r[0].significant for r in run(n, [p, p], seed=n)])
    assert abs(fpr - 0.05) < band(0.05), fpr


def test_familywise_error_with_two_challengers_is_controlled():
    fwer = np.mean([any(c.significant for c in r) for r in run(3000, [0.05] * 3, seed=1)])
    assert fwer <= 0.05 + band(0.05), fwer


@pytest.mark.parametrize("lift", [0.10, 0.50])
def test_confidence_interval_coverage(lift):
    """The 95% ranges (difference and Fieller relative) should contain the truth 95% of the time, even for big lifts."""
    p1 = 0.05
    p2 = p1 * (1 + lift)
    res = run(10_000, [p1, p2], seed=2)
    cover_diff = np.mean([r[0].ci_diff[0] <= p2 - p1 <= r[0].ci_diff[1] for r in res])
    cover_rel = np.mean([r[0].ci_rel[0] <= lift <= r[0].ci_rel[1] for r in res])
    assert abs(cover_diff - 0.95) < band(0.95), cover_diff
    assert abs(cover_rel - 0.95) < band(0.95), cover_rel


@pytest.mark.parametrize("base, mde, k", [(0.05, 0.10, 2), (0.10, 0.15, 3)])
def test_planned_sample_size_delivers_planned_power(base, mde, k):
    n = se.sample_size(base, mde, variants=k)
    rates = [base] + [base * (1 + mde)] * (k - 1)
    res = run(n, rates, sims=3000, seed=3)
    power = np.mean([r[0].significant and r[0].diff > 0 for r in res])
    assert abs(power - 0.80) < band(0.80, 3000), power


def test_relative_range_never_contradicts_the_significance_call():
    """The chart shows a relative range; the verdict uses the test. With Fieller's interval they must always agree,
    including with uneven traffic splits and every confidence level."""
    rng = np.random.default_rng(4)
    checked = 0
    for _ in range(20_000):
        n1, n2 = int(rng.integers(300, 40_000)), int(rng.integers(300, 40_000))
        p1 = float(rng.uniform(0.01, 0.3))
        p2 = p1 * float(rng.uniform(0.7, 1.4))
        vs = [Variant("A", n1, int(rng.binomial(n1, p1))), Variant("B", n2, int(rng.binomial(n2, p2)))]
        c = se.compare_conversions(vs, alpha=float(rng.choice([0.01, 0.05, 0.1])))[0]
        if c.ci_rel is None:
            continue
        checked += 1
        assert (c.ci_rel[0] > 0 or c.ci_rel[1] < 0) == c.significant, (vs, c)
        assert c.ci_rel[0] <= c.rel_lift <= c.ci_rel[1]
    assert checked > 19_000


def test_welch_false_positive_rate_on_skewed_revenue():
    """Revenue per visitor is mostly zeros plus a long tail. Welch should still hold alpha at realistic sizes."""
    rng = np.random.default_rng(5)
    hits = 0
    sims = 2000
    for _ in range(sims):
        groups = []
        for name in "AB":
            n = 5000
            buy = rng.random(n) < 0.04
            groups.append(se.summarize(name, np.where(buy, rng.lognormal(3.8, 0.7, n), 0.0)))
        hits += se.compare_means(groups)[0].significant
    assert abs(hits / sims - 0.05) < band(0.05, sims), hits / sims


def test_bayes_probability_is_calibrated():
    """Among A/A tests, 'chance B is best' should be roughly uniform: about 10% of tests show > 90%."""
    rng = np.random.default_rng(6)
    probs = []
    for _ in range(600):
        vs = [Variant("A", 4000, int(rng.binomial(4000, 0.05))), Variant("B", 4000, int(rng.binomial(4000, 0.05)))]
        probs.append(se.bayes_conversions(vs, draws=20_000, seed=int(rng.integers(1e9))).prob_best["B"])
    share = np.mean(np.array(probs) > 0.9)
    assert abs(share - 0.10) < band(0.10, 600), share


def test_peeking_simulation_shows_inflation_but_single_look_is_fine():
    r = se.simulate_peeking(0.05, 1000, 28, sims=4000, seed=7)
    assert abs(r.false_positive_once - 0.05) < band(0.05)
    assert r.false_positive_peeking > 0.15
    assert len(r.first_false_alarm_day) == round(r.false_positive_peeking * 4000)
