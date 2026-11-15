"""Lift Lab - an A/B test analyzer for marketers.   Run:  streamlit run app.py"""
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import insights as ins
import stats_engine as se
import ui

st.set_page_config(page_title="Lift Lab", page_icon="🧪", layout="wide")
ui.inject_css()
T = ui.tokens()
SERIES = T["series"]
PCT = st.column_config.NumberColumn(format="%.2f%%")


@st.cache_data
def load_sample() -> pd.DataFrame:
    return data.make_sample()


@st.cache_data
def run_bayes(variants: tuple, control: int) -> se.BayesResult:
    return se.bayes_conversions([se.Variant(*v) for v in variants], control)


def forest(rows: list[tuple], axis_title: str, tickformat: str, label_fmt, hover_fmt) -> go.Figure:
    """Interval chart: rows = (name, estimate, low, high). First row on top; zero line marks 'no change'."""
    fig = go.Figure()
    fig.add_vline(x=0, line_width=1.5, line_color=T["axis"])
    for name, est, lo, hi in rows:
        fig.add_trace(go.Scatter(x=[lo, hi], y=[name, name], mode="lines", line=dict(color=color[name], width=8),
                                 opacity=0.35, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=[est], y=[name], mode="markers+text", text=[label_fmt(est)], textposition="top center",
            textfont=dict(color=T["text1"], size=13), showlegend=False,
            marker=dict(size=14, color=color[name], line=dict(color=T["card"], width=2)),
            hovertemplate=f"{escape(name)}<br>{hover_fmt(est)} (range {hover_fmt(lo)} to {hover_fmt(hi)})<extra></extra>"))
    fig = ui.style(fig, 110 + 80 * len(rows))
    fig.update_xaxes(tickformat=tickformat, title=axis_title)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=T["text2"]), ticklabelstandoff=8,
                     autorange=False, range=[len(rows) - 0.35, -0.75])
    return fig


@st.cache_data
def run_peeking(baseline: float, daily: int, days: int, sims: int, alpha: float) -> se.PeekingResult:
    return se.simulate_peeking(baseline, daily, days, sims, alpha)


# ------------------------------------------------------------------ sidebar: data + settings
with st.sidebar:
    ui.brand()
    ui.section("Your test")
    source = st.radio("Data source", ["Sample test", "Enter numbers", "Upload CSV"], label_visibility="collapsed",
                      help="Upload one row per visitor with columns variant, converted (0/1) and optional revenue.")
    raw, error = None, None
    if source == "Sample test":
        raw = load_sample()
        st.caption(data.SAMPLE_STORY)
    elif source == "Upload CSV":
        up = st.file_uploader("CSV: variant, converted, revenue (optional)", type="csv")
        if up is None:
            st.info("Showing the sample test until you upload a file.", icon=":material/info:")
            raw = load_sample()
        else:
            try:
                raw = data.clean_upload(pd.read_csv(up))
                for note in raw.attrs.get("notes", []):
                    st.warning(note, icon=":material/warning:")
            except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
                error = "The file is empty." if isinstance(e, pd.errors.EmptyDataError) else str(e)
    else:
        manual = st.data_editor(
            pd.DataFrame({"Variant": ["A (control)", "B"], "Visitors": [10_000, 10_000], "Conversions": [410, 470]}),
            num_rows="dynamic", hide_index=True, width="stretch", key="manual",
            column_config={"Visitors": st.column_config.NumberColumn(min_value=0, step=1, format="%d"),
                           "Conversions": st.column_config.NumberColumn(min_value=0, step=1, format="%d")})
        st.caption("Up to 3 rows. The first row is the control unless you pick another below.")

    st.divider()
    ui.section("Settings")
    conf = st.select_slider("Confidence level", options=[0.90, 0.95, 0.99], value=0.95,
                            format_func=lambda v: f"{v:.0%}",
                            help="95% is the usual standard. Higher means fewer false winners but longer tests.")
    alpha = round(1 - conf, 4)

# Build the variant list (with friendly errors)
variants, has_revenue = [], False
if error is None:
    try:
        if source == "Enter numbers":
            m = manual.dropna(how="all").copy()
            for col in ("Visitors", "Conversions"):
                m[col] = pd.to_numeric(m[col], errors="coerce").fillna(0).astype(int)
            m["Variant"] = m["Variant"].fillna("").astype(str).str.strip()
            variants = [se.Variant(r.Variant, r.Visitors, r.Conversions) for r in m.itertuples()]
        else:
            variants = data.to_variants(raw)
            has_revenue = "revenue" in raw.columns
        se.validate(variants)
    except (ValueError, TypeError) as e:
        error = str(e)

with st.sidebar:
    if variants and error is None:
        names = [v.name for v in variants]
        control = names.index(st.selectbox("Control (the current version)", names, index=0))
        equal = st.toggle("I planned an equal traffic split", value=True,
                          help="Used to check for a sample ratio mismatch (a broken traffic split).")
        split = None
        if not equal:
            st.caption("Planned share of traffic per variant (%)")
            split = [st.number_input(n, 1.0, 98.0, round(100 / len(names), 1), 1.0, key=f"split_{n}") for n in names]

if error:
    ui.hero("Something needs fixing", "Lift Lab", "Find out if your A/B test really won.", [])
    st.error(error, icon=":material/error:")
    st.stop()

ctrl = variants[control]
comps = se.compare_conversions(variants, alpha, control)
bayes = run_bayes(tuple((v.name, v.visitors, v.conversions) for v in variants), control)
srm = se.srm_check([v.visitors for v in variants], split)
verdict = ins.decide(variants, comps, bayes, srm, alpha, control)
color = {v.name: SERIES[i] for i, v in enumerate(variants)}
total_visitors = sum(v.visitors for v in variants)

ui.hero({"Sample test": "Sample test · synthetic", "Enter numbers": "Your numbers", "Upload CSV": "Uploaded data"}[source],
        "Lift Lab", "Find out if your A/B test really won, how sure you can be, and what to do next.",
        [("Visitors", f"{total_visitors:,}"), ("Variants", str(len(variants))), ("Confidence", f"{conf:.0%}"),
         ("Control", ctrl.name)])

tabs = st.tabs([":material/gavel: Verdict", ":material/payments: Revenue", ":material/straighten: Plan a test",
                ":material/visibility: Peeking lab", ":material/table_chart: Data"])

# ------------------------------------------------------------------ verdict
with tabs[0]:
    ui.verdict(verdict.kind, verdict.tag, verdict.headline, verdict.lines)

    by_name = {c.name: c for c in comps}
    cards = []
    for v in variants:
        rows = [("Chance of being best", f"<b>{bayes.prob_best[v.name]:.1%}</b>")]
        if v.name == ctrl.name:
            role = "Control"
            rows.insert(0, ("Conversions", f"<b>{v.conversions:,}</b>"))
        else:
            c = by_name[v.name]
            role = "Challenger"
            lift = ins.spct(c.rel_lift) if c.rel_lift is not None else f"{c.diff * 100:+.2f} pp"
            if not c.reliable:
                kind, note = "neutral", " · needs more data"
            else:
                kind = "neutral" if not c.significant else ("good" if c.diff > 0 else "bad")
                note = " · significant" if c.significant else ""
            rng = ins.effect_range(c)
            rows.insert(0, ("Lift vs control", ui.pill(lift + note, kind)))
            rows.insert(1, (ins.level_text(c).capitalize(), f"<b>{escape(rng)}</b>"))
            rows.insert(2, ("p-value" + (" (adjusted)" if len(comps) > 1 else ""), f"<b>{ins.pnum(c.p_adjusted)}</b>"))
        cards.append({"name": v.name, "role": role, "color": color[v.name], "rate": ins.pct(v.rate),
                      "sub": f"{v.conversions:,} of {v.visitors:,} visitors converted", "rows": rows})
    ui.variant_cards(cards)

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        lvl = comps[0].ci_level
        ui.section("Lift vs control", f"dots = best estimate, bars = {lvl * 100:.1f}".rstrip("0").rstrip(".")
                   + "% range · crossing 0 means not proven")
        rows = [(c.name, c.rel_lift, *c.ci_rel) for c in comps if c.ci_rel is not None]
        if rows:
            ui.show(forest(rows, "Relative lift in conversion rate", "+.0%", ins.spct, ins.spct))
        else:
            st.caption("No relative range: the control has no conversions yet.")
        ok = not srm.mismatch
        st.markdown(f"{'✅' if ok else '⛔'} **Traffic split check {'passed' if ok else 'failed'}**: "
                    f"chi-square p = {srm.p_value:.3g}" + ("" if ok else " (below 0.001, so the split is broken)"))
    with right, st.container(border=True):
        ui.section("How sure are we?", "likely conversion rate of each variant (Bayesian view)")
        lo = min(v.rate for v in variants)
        hi = max(v.rate for v in variants)
        sd = max(np.sqrt(v.rate * (1 - v.rate) / v.visitors) for v in variants) or 0.001
        xs = np.linspace(max(lo - 5 * sd, 0), min(hi + 5 * sd, 1), 400)
        fig = go.Figure()
        placed = []  # (x, label) of direct labels already drawn, to stack labels whose peaks coincide
        span = (xs[-1] - xs[0]) * 100
        for v in variants:
            ys = se.beta_pdf(xs, 1 + v.conversions, 1 + v.visitors - v.conversions)
            fig.add_trace(go.Scatter(x=xs * 100, y=ys, name=v.name, mode="lines", line=dict(color=color[v.name], width=2),
                                     fill="tozeroy", fillcolor=ui.rgba(color[v.name], 0.13),
                                     hovertemplate=f"{escape(v.name)}: %{{x:.2f}}%<extra></extra>"))
            k = int(np.argmax(ys))
            px_ = xs[k] * 100
            clash = sum(abs(px_ - x0) < span * 0.06 for x0 in placed)
            placed.append(px_)
            fig.add_annotation(x=px_, y=ys[k], text=escape(v.name.split(":")[0]), showarrow=False, yshift=12 + 16 * clash,
                               font=dict(color=T["text1"], size=12))
        fig = ui.style(fig, 110 + 80 * len(comps), legend=True)
        fig.update_layout(margin=dict(t=56), legend=dict(y=1.0, yanchor="bottom", x=0))
        fig.update_xaxes(ticksuffix="%", title="Conversion rate")
        fig.update_yaxes(showticklabels=False, showgrid=False)
        ui.show(fig)
        ch = [c for c in comps]
        st.markdown(" · ".join(f"**{bayes.prob_beats_control[c.name]:.1%}** chance {escape(c.name)} beats control"
                               for c in ch))

    with st.expander("Show the numbers and the method"):
        tbl = pd.DataFrame([{"Variant": c.name, "Rate": c.rate * 100, "Control rate": c.control_rate * 100,
                             "Lift": None if c.rel_lift is None else c.rel_lift * 100,
                             "Range low": None if c.ci_rel is None else c.ci_rel[0] * 100,
                             "Range high": None if c.ci_rel is None else c.ci_rel[1] * 100,
                             "z": c.z, "p": c.p_value, "p adjusted": c.p_adjusted, "Significant": c.significant}
                            for c in comps])
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={"Rate": PCT, "Control rate": PCT, "Lift": PCT, "Range low": PCT, "Range high": PCT,
                                    "z": st.column_config.NumberColumn(format="%.2f"),
                                    "p": st.column_config.NumberColumn(format="%.4f"),
                                    "p adjusted": st.column_config.NumberColumn(format="%.4f")})
        st.markdown(
            "- **Test:** two-sided z-test with the unpooled standard error, the same error used for the interval, "
            "so *significant* and *range excludes 0* always agree.\n"
            "- **Several challengers:** Bonferroni correction (p × number of challengers; range at 1 − α/m).\n"
            "- **Relative-lift range:** Fieller's interval, found by inverting the same z-test, so it never "
            "contradicts the significance call and stays calibrated for big lifts.\n"
            "- **Small samples:** no winner or loser is called until every version has 10+ conversions and "
            "10+ non-conversions.\n"
            "- **Chance of being best:** Beta(1, 1) priors, 200,000 seeded Monte Carlo draws.\n"
            "- **Traffic split check:** chi-square goodness of fit, flagged below p = 0.001.")

# ------------------------------------------------------------------ revenue
with tabs[1]:
    if not has_revenue:
        st.info("Revenue needs visitor-level data with a revenue column. Try the **Sample test** or **Upload CSV**.",
                icon=":material/info:")
    else:
        names = [v.name for v in variants]
        ordered = names[control:control + 1] + [n for i, n in enumerate(names) if i != control]
        for per, metric, desc in [("visitor", "revenue per visitor", "everyone counts, including people who didn't buy"),
                                  ("order", "average order value", "buyers only")]:
            groups = data.revenue_groups(raw, ordered, per)
            try:
                res = se.compare_means(groups, alpha, 0)
            except ValueError:
                with st.container(border=True):
                    ui.section(metric.capitalize(), desc)
                    st.info(f"Not enough data for {metric}: every variant needs at least 2 "
                            f"{'visitors' if per == 'visitor' else 'buyers'}.", icon=":material/info:")
                continue
            with st.container(border=True):
                ui.section(metric.capitalize(), desc + " · Welch's t-test")
                cards = [ui.kpi(g.name, f"${g.mean:.2f}", f"n = {g.n:,} · sd ${g.sd:.2f}", accent=(i == 0))
                         for i, g in enumerate(groups)]
                ui.kpi_row(cards + [""] * (4 - len(cards)))
                for r in res:
                    st.markdown(ins.revenue_sentence(r, metric), unsafe_allow_html=True)
                signed_money = lambda x: ins.money(x, True)  # noqa: E731
                ui.show(forest([(r.name, r.diff, *r.ci_diff) for r in res], f"Difference in {metric} vs control",
                               "$,.2f", signed_money, signed_money))
        st.caption("Revenue is noisy: a few big orders swing the average. A conversion winner isn't automatically a "
                   "revenue winner, so check both before shipping. Average order value only looks at buyers, and a "
                   "variant that changes *who* buys changes it too, so treat it as a clue rather than proof of cause. "
                   "Revenue per visitor is the fair comparison.")

# ------------------------------------------------------------------ plan
with tabs[2]:
    st.markdown("Decide the sample size **before** the test starts, then wait for it. That's what keeps the false-winner "
                "rate at the level you chose.")
    c1, c2, c3, c4 = st.columns(4)
    base_default = round(min(max(ctrl.rate * 100, 0.1), 99.0), 2)
    baseline = c1.number_input("Current conversion rate (%)", 0.01, 99.0, base_default, 0.1, format="%.2f") / 100
    mde = c2.number_input("Smallest lift worth detecting (%)", 0.5, 500.0, 10.0, 1.0, format="%.1f",
                          help="Relative lift. 10% means 4.0% → 4.4%.") / 100
    power = c3.select_slider("Power", [0.8, 0.85, 0.9, 0.95], value=0.8, format_func=lambda v: f"{v:.0%}",
                             help="Chance of detecting the lift if it's real. 80% is standard.")
    k = c4.selectbox("Variants (incl. control)", [2, 3], index=0)
    d1, d2, _ = st.columns([1, 1, 2])
    daily = d1.number_input("Visitors per day", 10, 10_000_000, 3_000, 100)
    share = d2.slider("Share of traffic in the test", 5, 100, 100, 5, format="%d%%") / 100
    try:
        n = se.sample_size(baseline, mde, True, alpha, power, k)
        days = se.test_duration_days(n, k, daily, share)
        current = se.detectable_effect(min(v.visitors for v in variants), ctrl.rate, alpha, power, len(variants)) \
            if 0 < ctrl.rate < 1 else float("inf")
        ui.kpi_row([
            ui.kpi("Visitors per variant", f"{n:,}", f"to detect {mde:.0%} lift at {power:.0%} power", accent=True),
            ui.kpi("Total visitors", f"{n * k:,}", f"{k} variants"),
            ui.kpi("Test length", f"{days:,} day{'s' if days != 1 else ''}",
                   "run full weeks to cover weekday effects" if days < 7 else f"about {days / 7:.1f} weeks"),
            ui.kpi("Your current data", "∞" if current == float("inf") else f"{current:.0%}",
                   "smallest lift it can reliably detect"),
        ])
        with st.container(border=True):
            ui.section("Power vs sample size", "how likely the test is to catch a real lift of this size")
            grid = np.unique(np.linspace(max(20, n * 0.1), n * 2.2, 160).astype(int))
            pw = [se.power_at(int(g), baseline, mde, True, alpha, k) for g in grid]
            fig = go.Figure(go.Scatter(x=grid, y=np.array(pw) * 100, mode="lines", line=dict(color=T["brand"], width=2.5),
                                       hovertemplate="%{x:,} per variant<br>power %{y:.1f}%<extra></extra>"))
            fig.add_hline(y=power * 100, line_dash="dot", line_color=T["axis"])
            fig.add_trace(go.Scatter(x=[n], y=[power * 100], mode="markers+text", text=[f"{n:,}"],
                                     textposition="middle left", textfont=dict(color=T["text1"]),
                                     marker=dict(size=12, color=T["brand"], line=dict(color=T["card"], width=2)),
                                     hoverinfo="skip"))
            fig = ui.style(fig, 300)
            fig.update_xaxes(title="Visitors per variant", separatethousands=True)
            fig.update_yaxes(title="Power", ticksuffix="%", range=[0, 101])
            ui.show(fig)
        with st.container(border=True):
            ui.section("Quick reference", f"baseline {baseline:.2%}, {conf:.0%} confidence, {power:.0%} power")
            rows = []
            for m_ in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
                try:
                    nn = se.sample_size(baseline, m_, True, alpha, power, k)
                    rows.append({"Lift to detect": f"{m_:.0%}", "Per variant": nn, "Total": nn * k,
                                 "Days": se.test_duration_days(nn, k, daily, share)})
                except ValueError:
                    pass
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"Per variant": st.column_config.NumberColumn(format="localized"),
                                        "Total": st.column_config.NumberColumn(format="localized")})
    except ValueError as e:
        st.error(str(e), icon=":material/error:")

# ------------------------------------------------------------------ peeking lab
with tabs[3]:
    st.markdown("**What happens if you check results every day and stop as soon as it looks significant?** "
                "This simulates thousands of A/A tests, where both versions are identical, so every \"winner\" "
                "is a false alarm.")
    p1, p2, p3, p4 = st.columns(4)
    pk_base = p1.number_input("Conversion rate (%)", 0.1, 90.0, round(min(max(ctrl.rate * 100, 0.1), 90.0), 2), 0.1,
                              key="pk_base") / 100
    pk_daily = p2.number_input("Visitors per variant per day", 50, 100_000, 1_000, 50)
    pk_days = p3.slider("Days", 7, 60, 28)
    pk_sims = p4.select_slider("Simulated tests", [500, 1000, 2000, 5000], value=2000)
    res = run_peeking(pk_base, int(pk_daily), int(pk_days), int(pk_sims), alpha)
    ratio = res.false_positive_peeking / res.false_positive_once if res.false_positive_once else float("inf")
    ui.kpi_row([
        ui.kpi("Look once, at the end", f"{res.false_positive_once:.1%}", f"false winners (you chose {alpha:.0%})"),
        ui.kpi("Peek every day", f"{res.false_positive_peeking:.1%}", "false winners if you stop at first 'significant'",
               accent=True),
        ui.kpi("Inflation", f"{ratio:.1f}×", "more false winners from peeking"),
        ui.kpi("Median first false alarm", f"day {int(np.median(res.first_false_alarm_day)) if len(res.first_false_alarm_day) else '-'}",
               f"of {pk_days}"),
    ])
    with st.container(border=True):
        ui.section("p-value over time in 24 simulated A/A tests",
                   "each line is a test with no real difference · below the dotted line looks 'significant'")
        fig = go.Figure()
        days_axis = np.arange(1, pk_days + 1)
        for i, path in enumerate(res.example_paths):
            crossed = bool((path < alpha).any())
            fig.add_trace(go.Scatter(x=days_axis, y=path, mode="lines", showlegend=False,
                                     line=dict(color=SERIES[1] if crossed else T["axis"], width=2 if crossed else 1),
                                     opacity=0.95 if crossed else 0.6,
                                     hovertemplate=f"test {i + 1}<br>day %{{x}}: p = %{{y:.3f}}<extra></extra>"))
        fig.add_hline(y=alpha, line_dash="dot", line_color=T["text2"],
                      annotation_text=f"p = {alpha:g}", annotation_position="top left",
                      annotation_font_color=T["text2"])
        fig = ui.style(fig, 340)
        fig.update_xaxes(title="Day of test")
        fig.update_yaxes(title="p-value", type="log", range=[np.log10(0.002), 0.02],
                         tickvals=[0.005, 0.01, 0.05, 0.1, 0.5, 1], ticktext=["0.005", "0.01", "0.05", "0.1", "0.5", "1"])
        ui.show(fig)
    st.markdown(f"Orange lines dipped below p = {alpha:g} at some point, so a daily peeker would have shipped a dud. "
                "**The fix:** pick the sample size up front (see *Plan a test*) and only judge the result once you reach it.")

# ------------------------------------------------------------------ data
with tabs[4]:
    summary = pd.DataFrame([{"Variant": v.name, "Visitors": v.visitors, "Conversions": v.conversions,
                             "Conversion rate": v.rate * 100} for v in variants])
    if has_revenue:
        rev = raw.groupby("variant")["revenue"].sum()
        summary["Revenue"] = summary["Variant"].map(rev).round(2)
    with st.container(border=True):
        ui.section("Summary", "what the analysis uses")
        st.dataframe(summary, hide_index=True, width="stretch",
                     column_config={"Conversion rate": PCT, "Visitors": st.column_config.NumberColumn(format="localized"),
                                    "Conversions": st.column_config.NumberColumn(format="localized"),
                                    "Revenue": st.column_config.NumberColumn(format="dollar")})
        results = pd.DataFrame([{"variant": c.name, "control": ctrl.name, "rate": round(c.rate, 6),
                                 "control_rate": round(c.control_rate, 6),
                                 "relative_lift": None if c.rel_lift is None else round(c.rel_lift, 6),
                                 "range_low": None if c.ci_rel is None else round(c.ci_rel[0], 6),
                                 "range_high": None if c.ci_rel is None else round(c.ci_rel[1], 6),
                                 "p_value": c.p_value, "p_adjusted": c.p_adjusted, "significant": c.significant,
                                 "prob_best": bayes.prob_best[c.name]} for c in comps])
        d1, d2 = st.columns(2)
        d1.download_button("Download results (CSV)", results.to_csv(index=False), "lift_lab_results.csv", "text/csv",
                           icon=":material/download:", width="stretch", type="primary")
        d2.download_button("Download the sample data (CSV)", load_sample().to_csv(index=False),
                           "lift_lab_sample_test.csv", "text/csv", icon=":material/dataset:", width="stretch")
    with st.container(border=True):
        ui.section("Upload format", "one row per visitor")
        st.markdown("| Column | Required | Values |\n|---|---|---|\n"
                    "| `variant` | yes | the version the visitor saw (also accepts `group`, `arm`) |\n"
                    "| `converted` | yes | 0/1, yes/no or true/false (also `conversion`, `purchased`) |\n"
                    "| `revenue` | no | order value, 0 if they didn't buy (also `value`, `amount`) |\n\n"
                    "Two or three variants. A variant named *control* or starting with *A* is the default control.")
        if raw is not None:
            st.caption("A few rows from the data (buyers and non-buyers)")
            preview = pd.concat([raw[raw["converted"] == 1].head(4), raw[raw["converted"] == 0].head(4)]).sort_index()
            st.dataframe(preview, hide_index=True, width="stretch",
                         column_config={"revenue": st.column_config.NumberColumn(format="dollar")}
                         if "revenue" in preview else None)
