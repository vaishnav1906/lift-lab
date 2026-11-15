"""CSV handling, the sample experiment, and the plain-English verdict logic."""
import pandas as pd
import pytest

import data
import insights as ins
import stats_engine as se
from stats_engine import Variant


# ---------------------------------------------------------------- CSV parsing
def test_aliases_and_yes_no_values_are_understood():
    raw = pd.DataFrame({"Group": ["control", "treatment", "control", "treatment"],
                        "Purchased": ["yes", "No", "TRUE", "y"], "Amount": ["10.5", "0", "3", "7"]})
    df = data.clean_upload(raw)
    assert list(df.columns) == ["variant", "converted", "revenue"]
    assert df["converted"].tolist() == [1, 0, 1, 1]
    v = data.to_variants(df)
    assert [x.name for x in v] == ["control", "treatment"] and v[0].conversions == 2


@pytest.mark.parametrize("raw, msg", [
    (pd.DataFrame(), "empty"),
    (pd.DataFrame({"variant": ["A", "B"], "clicks": [1, 0]}), "converted"),
    (pd.DataFrame({"variant": ["A", "B"], "converted": [1, 2]}), "0/1"),
    (pd.DataFrame({"variant": ["A", "B"], "converted": ["maybe", "yes"]}), "maybe"),
    (pd.DataFrame({"variant": ["A", "A"], "converted": [1, 0]}), "one variant"),
    (pd.DataFrame({"variant": list("ABCD"), "converted": [1, 0, 1, 0]}), "up to 3"),
    (pd.DataFrame({"variant": ["A", "B"], "converted": [1, 1], "revenue": [-5, 3]}), "negative"),
])
def test_bad_uploads_get_clear_errors(raw, msg):
    with pytest.raises(ValueError, match=msg):
        data.clean_upload(raw)


def test_control_detection_prefers_a_or_control():
    df = pd.DataFrame({"variant": ["B new", "A old", "B new"], "converted": [1, 0, 0]})
    assert [v.name for v in data.to_variants(df)] == ["A old", "B new"]


def test_sample_is_deterministic_and_tells_the_intended_story():
    df1, df2 = data.make_sample(), data.make_sample()
    pd.testing.assert_frame_equal(df1, df2)
    v = data.to_variants(df1)
    assert [x.name[0] for x in v] == ["A", "B", "C"]
    comps = se.compare_conversions(v)
    assert comps[0].significant and comps[0].diff > 0      # B wins on conversion
    assert not comps[1].significant                         # C does nothing
    rpv = se.compare_means(data.revenue_groups(df1, [x.name for x in v], "visitor"))
    assert not rpv[0].significant                           # ...but B's revenue gain isn't proven


def test_revenue_groups_split_visitors_and_buyers():
    df = pd.DataFrame({"variant": ["A", "A", "A", "B", "B"], "converted": [1, 0, 1, 1, 0],
                       "revenue": [10.0, 0.0, 30.0, 20.0, 0.0]})
    rpv = data.revenue_groups(df, ["A", "B"], "visitor")
    aov = data.revenue_groups(df, ["A", "B"], "order")
    assert rpv[0].mean == pytest.approx(40 / 3) and rpv[0].n == 3
    assert aov[0].mean == pytest.approx(20.0) and aov[0].n == 2


# ---------------------------------------------------------------- verdicts
def verdict_for(vs, split=None, alpha=0.05):
    comps = se.compare_conversions(vs, alpha)
    return ins.decide(vs, comps, se.bayes_conversions(vs, draws=20_000), se.srm_check([v.visitors for v in vs], split),
                      alpha)


def test_verdict_winner():
    v = verdict_for([Variant("A", 20000, 800), Variant("B", 20000, 960)])
    assert v.kind == "good" and v.headline == "B beats A" and "per 10,000 visitors" in " ".join(v.lines)


def test_verdict_loser():
    v = verdict_for([Variant("A", 20000, 960), Variant("B", 20000, 800)])
    assert v.kind == "bad" and "worse" in v.headline


def test_verdict_broken_split_overrides_everything():
    v = verdict_for([Variant("A", 20000, 800), Variant("B", 23000, 1200)])
    assert v.kind == "bad" and v.tag == "Check your setup"


def test_verdict_not_enough_data():
    v = verdict_for([Variant("A", 400, 12), Variant("B", 410, 15)])
    assert v.kind == "warn" and "Not enough data" in v.headline


def test_verdict_no_clear_winner_with_plenty_of_data():
    v = verdict_for([Variant("A", 200_000, 8000), Variant("B", 200_000, 8010)])
    assert v.kind == "neutral" and "No significant difference" in v.headline


def test_verdict_escapes_user_supplied_names():
    v = verdict_for([Variant("A", 20000, 800), Variant("<script>x</script>", 20000, 960)])
    assert "<script>" not in " ".join(v.lines)


def test_formatting_helpers():
    assert ins.money(-0.09, True) == "−$0.09" and ins.money(0.55, True) == "+$0.55" and ins.money(1234.5) == "$1,234.50"
    assert ins.spct(0.179) == "+17.9%" and ins.pct(0.0399) == "3.99%"


# ---------------------------------------------------------------- review follow-ups
def test_no_winner_with_tiny_counts_even_if_p_is_small():
    vs = [Variant("A", 100, 0), Variant("B", 100, 4)]
    c = se.compare_conversions(vs)[0]
    assert c.p_value < 0.05 and not c.reliable
    v = verdict_for(vs)
    assert v.kind == "warn" and v.tag == "Keep going"


def test_unequal_split_near_boundary_is_described_consistently():
    vs = [Variant("A", 36_000, 171), Variant("B", 4_000, 30)]
    v = verdict_for(vs, split=[90, 10])
    c = se.compare_conversions(vs)[0]
    assert not c.significant and c.ci_rel[0] < 0 < c.ci_rel[1]
    assert v.kind in {"warn", "neutral"} and "includes no difference" in " ".join(v.lines)


def test_control_detection_ignores_names_that_merely_start_with_a():
    assert not data.looks_like_control("Aggressive_CTA") and not data.looks_like_control("Alt")
    assert data.looks_like_control("A: Buy now") and data.looks_like_control("control_v1")
    df = pd.DataFrame({"variant": ["B_original", "Aggressive_CTA", "B_original"], "converted": [1, 0, 0]})
    assert [v.name for v in data.to_variants(df)] == ["B_original", "Aggressive_CTA"]


def test_blank_conversions_are_rejected_and_blank_revenue_is_reported():
    with pytest.raises(ValueError, match="blank"):
        data.clean_upload(pd.DataFrame({"variant": ["A", "B", "B"], "converted": [1, None, 0]}))
    df = data.clean_upload(pd.DataFrame({"variant": ["A", "B", "A", "B"], "converted": [1, 1, 0, 0],
                                         "revenue": [10, None, 0, 0]}))
    assert "counted as $0" in df.attrs["notes"][0]


def test_wording_helpers_from_review():
    assert ins.pval(0.00001) == "p < 0.0001" and ins.pval(0.0049) == "p = 0.0049"
    assert ins.per10k(0.0004) == "4.0" and ins.per10k(0.0123) == "123"
    assert ins.pp_range(-0.0261, -0.0139) == "−2.61 to −1.39 pp" and ins.spct(-0.021) == "−2.1%"


def test_blank_variant_cells_are_dropped_not_crashing():
    raw = pd.DataFrame({"variant": ["A", "A", "B", "B", None], "converted": [1, 0, 1, 0, 1]})
    df = data.clean_upload(raw)
    assert len(df) == 4 and [v.visitors for v in data.to_variants(df)] == [2, 2]


def test_thin_variant_does_not_hide_a_clear_winner():
    vs = [Variant("A", 20_000, 800), Variant("B", 20_000, 1100), Variant("C", 20_000, 9)]
    v = verdict_for(vs)
    assert v.kind == "good" and v.headline == "B beats A"
    assert "C has too few conversions" in " ".join(v.lines)


def test_zero_conversion_challenger_shows_points_not_a_fake_relative_range():
    c = se.compare_conversions([Variant("A", 2000, 40), Variant("B", 2000, 0)])[0]
    assert not c.reliable and ins.effect_range(c).endswith("pp") and ins.pnum(0.00001) == "< 0.0001"
