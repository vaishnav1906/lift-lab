"""Turn test results into a plain-English verdict. Pure functions, so the decision logic is unit-tested."""
from __future__ import annotations

from dataclasses import dataclass, field
from html import escape

import stats_engine as se

MIN_CONVERSIONS = 50      # below this per arm, call it "keep going" even if nothing is significant
MAX_RANGE_WIDTH = 0.40    # a relative range wider than 40 points is too vague to act on


def pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%"


def spct(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%".replace("-", "−")   # typographic minus, matching the money format


def range_text(lo: float, hi: float, d: int = 1) -> str:
    return f"{spct(lo, d)} to {spct(hi, d)}"


def pp_range(lo: float, hi: float) -> str:
    """Absolute difference in percentage points."""
    return f"{lo * 100:+.2f} to {hi * 100:+.2f} pp".replace("-", "−")


def money(x: float, signed: bool = False, symbol: str = "$") -> str:
    """-0.09 -> '−$0.09', signed 0.55 -> '+$0.55'."""
    sign = "−" if x < 0 else ("+" if signed else "")
    return f"{sign}{symbol}{abs(x):,.2f}"


def pval(p: float) -> str:
    """'p < 0.0001' or 'p = 0.0049'."""
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def pnum(p: float) -> str:
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def per10k(x: float) -> str:
    v = abs(x) * 10_000
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


@dataclass
class Verdict:
    kind: str          # good | warn | bad | neutral
    tag: str
    headline: str
    lines: list[str] = field(default_factory=list)   # HTML-safe (dynamic parts escaped)


def level_text(c) -> str:
    lvl = f"{c.ci_level * 100:.1f}".rstrip("0").rstrip(".")
    return f"{lvl}% range"


def effect_range(c) -> str:
    """Relative range when it's meaningful; otherwise the absolute difference in percentage points."""
    return range_text(*c.ci_rel) if c.ci_rel is not None and c.reliable else pp_range(*c.ci_diff)


def decide(variants: list[se.Variant], comps: list[se.Comparison], bayes: se.BayesResult, srm: se.SRMResult,
           alpha: float, control: int = 0) -> Verdict:
    ctrl = variants[control]
    cname = escape(ctrl.name)
    m = len(comps)
    adj_note = f" (adjusted for {m} challengers)" if m > 1 else ""

    if srm.mismatch:
        got = ", ".join(f"{escape(v.name)} {v.visitors:,}" for v in variants)
        return Verdict("bad", "Check your setup", "The traffic split is off, so don't trust these results yet",
                       [f"Visitors: {got}. That's very unlikely to happen by chance with the split you planned "
                        f"(chi-square p = {srm.p_value:.1e}).",
                        "This usually means a bug in how visitors are assigned or tracked (redirects, bots, caching). "
                        "Fix it and rerun the test before deciding anything."])

    # Judge each comparison on its own: a thin variant shouldn't hide a clear result elsewhere.
    unreliable = [c for c in comps if not c.reliable]
    winners = [c for c in comps if c.reliable and c.significant and c.diff > 0]
    losers = [c for c in comps if c.reliable and c.significant and c.diff < 0]
    thin_note = (f"{', '.join(escape(c.name) for c in unreliable)} {'has' if len(unreliable) == 1 else 'have'} too few "
                 f"conversions to judge yet (needs {se.MIN_CELL}+ conversions and non-conversions)."
                 if unreliable else "")

    if unreliable and not winners and not losers:
        few = min(min(v.conversions, v.visitors - v.conversions) for v in variants)
        return Verdict("warn", "Keep going", "Too few conversions to call it",
                       [f"At least one version has only {few} conversion{'s' if few != 1 else ''} (or non-conversions). "
                        f"With counts this small the usual test isn't trustworthy, whatever the p-value says.",
                        f"Wait until every version has at least {se.MIN_CELL} conversions, and ideally plan the sample "
                        "size up front in <b>Plan a test</b>."])

    def effect_lines(c) -> list[str]:
        name = escape(c.name)
        change = f", a <b>{spct(c.rel_lift)}</b> change" if c.rel_lift is not None else ""
        out = [f"Conversion <b>{pct(c.control_rate)} → {pct(c.rate)}</b>{change} "
               f"({level_text(c)}: {effect_range(c)}){adj_note}."]
        lo, hi = sorted((abs(c.ci_diff[0]), abs(c.ci_diff[1])))
        word = "more" if c.diff > 0 else "fewer"
        out.append(f"That's roughly <b>{per10k(lo)} to {per10k(hi)} {word} conversions per 10,000 visitors</b> "
                   f"with {name}.")
        return out

    if winners:
        best = max(winners, key=lambda c: c.diff)
        lines = effect_lines(best)
        lines.append(f"<b>{bayes.prob_best[best.name]:.1%}</b> chance it's the best variant; "
                     f"{pval(best.p_adjusted)}"
                     f"{' (adjusted)' if m > 1 else ''}.")
        others = [c for c in winners if c is not best]
        if others:
            lines.append(f"{escape(others[0].name)} also beats {cname}, but by less.")
        for c in losers:
            lines.append(f"Note: {escape(c.name)} is significantly <b>worse</b> than {cname}.")
        if thin_note:
            lines.append(thin_note)
        return Verdict("good", "Winner", f"{best.name} beats {ctrl.name}", lines)

    if losers:
        worst = min(losers, key=lambda c: c.diff)
        return Verdict("bad", "Worse than control", f"{worst.name} performs worse than {ctrl.name}",
                       effect_lines(worst) + [f"Keep {cname}. Don't ship {escape(worst.name)}."]
                       + ([thin_note] if thin_note else []))

    best = max(comps, key=lambda c: c.diff)
    ahead = best.diff > 0
    lead = f"Best challenger so far: {escape(best.name)}" if ahead else \
        f"No challenger is ahead; the closest is {escape(best.name)}"
    change = f" at {spct(best.rel_lift)}" if best.rel_lift is not None else ""
    guess = f"{lead}{change} ({level_text(best)}: {effect_range(best)}), which still includes no difference."
    width = (best.ci_rel[1] - best.ci_rel[0]) if best.ci_rel is not None else float("inf")
    if min(v.conversions for v in variants) < MIN_CONVERSIONS or width > MAX_RANGE_WIDTH:
        return Verdict("warn", "Keep going", "Not enough data to call it yet",
                       [guess, "That range is too wide to act on: the real effect could be a solid win or a loss.",
                        "Use <b>Plan a test</b> to see how many visitors you need, and decide before you look again."])
    lo_txt, hi_txt = (spct(best.ci_rel[0]), spct(best.ci_rel[1])) if best.ci_rel is not None else ("?", "?")
    return Verdict("neutral", "No clear winner", f"No significant difference from {ctrl.name}",
                   [guess, f"The data make effects outside <b>{lo_txt} to {hi_txt}</b> unlikely for {escape(best.name)}.",
                    "If a lift inside that range would matter to you, plan a longer test. Otherwise keep the simpler "
                    "version."])


def revenue_sentence(r: se.WelchResult, metric: str, symbol: str = "$") -> str:
    name = escape(r.name)
    lo, hi = r.ci_diff
    lvl = f"{r.ci_level * 100:.1f}".rstrip("0").rstrip(".")
    rng = f"{lvl}% range {money(lo, True, symbol)} to {money(hi, True, symbol)}"
    rel = f" ({spct(r.rel_lift)})" if r.rel_lift is not None else ""
    if r.significant:
        word = "higher" if r.diff > 0 else "lower"
        return (f"{name}: {metric} is <b>{word}</b> by {money(abs(r.diff), False, symbol)}{rel}; {rng}, "
                f"{pval(r.p_adjusted)}.")
    return (f"{name}: {metric} {money(r.mean, False, symbol)} vs {money(r.control_mean, False, symbol)}{rel}, "
            f"but the {rng} includes zero, so it's <b>not proven</b> yet (p = {r.p_adjusted:.3f}).")
