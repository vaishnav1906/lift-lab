"""Look & feel for Lift Lab: tokens (light + dark), CSS, HTML pieces and a shared Plotly style."""
from html import escape

import plotly.graph_objects as go
import streamlit as st

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# Variant colours = validated categorical slots 1-3 (pass colour-blind checks in both modes; max 3 variants).
TOKENS = {
    "light": dict(
        card="#ffffff", card2="#f3f4fa", border="rgba(13,15,40,0.10)", border_solid="#e3e5ef",
        text1="#0d0f28", text2="#4b4f6b", muted="#8a8ea8", grid="#eceef5", axis="#c5c8d6",
        brand="#5b45e0", brand_text="#4a35cf", brand_soft="rgba(91,69,224,0.09)",
        series=["#2a78d6", "#eb6834", "#1baf7a"],
        good="#006300", good_bg="rgba(12,163,12,0.09)", warn="#8a5300", warn_bg="rgba(250,178,25,0.16)",
        bad="#b42323", bad_bg="rgba(208,59,59,0.09)", neutral_bg="rgba(13,15,40,0.04)",
        shadow="0 1px 2px rgba(13,15,40,0.04), 0 6px 20px rgba(13,15,40,0.05)",
    ),
    "dark": dict(
        card="#12152e", card2="#181c3a", border="rgba(255,255,255,0.10)", border_solid="#262a4d",
        text1="#eef0fb", text2="#c2c6dd", muted="#8a8ea8", grid="#22264a", axis="#353a63",
        brand="#8f80ff", brand_text="#a99dff", brand_soft="rgba(143,128,255,0.13)",
        series=["#3987e5", "#d95926", "#199e70"],
        good="#3fd13f", good_bg="rgba(12,163,12,0.16)", warn="#fab219", warn_bg="rgba(250,178,25,0.13)",
        bad="#ff7a7a", bad_bg="rgba(208,59,59,0.18)", neutral_bg="rgba(255,255,255,0.04)",
        shadow="0 1px 2px rgba(0,0,0,0.35)",
    ),
}


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> dict:
    return TOKENS[mode()]


def inject_css() -> None:
    t = tokens()
    a, b = t["series"][0], t["series"][1]
    _md_html(f"""
    <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
    <style>
    .block-container {{ padding-top: 2rem; max-width: 1240px; }}
    h1, h2, h3 {{ letter-spacing: -0.02em; }}
    .num {{ font-family: {MONO}; font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }}

    /* hero: an A|B split with a divider handle, the app's signature motif */
    .hero {{ position: relative; overflow: hidden; border-radius: 22px; border: 1px solid {t['border']};
             padding: 26px 30px 22px; margin-bottom: 16px; background: {t['card']}; box-shadow: {t['shadow']}; }}
    .hero::before {{ content: ""; position: absolute; inset: 0;
             background: linear-gradient(90deg, {a}1f 0%, {a}0a 46%, transparent 50%, {b}0a 54%, {b}24 100%); }}
    .hero::after {{ content: ""; position: absolute; top: 0; bottom: 0; left: 62%; width: 2px;
             background: linear-gradient(180deg, transparent, {t['brand']}, transparent); opacity: .55; }}
    .hero .knob {{ position: absolute; left: calc(62% - 13px); top: 50%; transform: translateY(-50%); width: 28px; height: 28px;
             border-radius: 50%; background: {t['card']}; border: 2px solid {t['brand']}; z-index: 2;
             display: grid; place-items: center; color: {t['brand']}; font-size: 12px; font-weight: 800; }}
    .hero .ab {{ position: absolute; top: 18px; font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 76px;
             line-height: 1; opacity: .13; z-index: 1; }}
    .hero .ab.a {{ left: calc(62% - 92px); color: {a}; }} .hero .ab.b {{ left: calc(62% + 22px); color: {b}; }}
    .hero .inner {{ position: relative; z-index: 3; max-width: 58%; }}
    .hero .eyebrow {{ color: {t['brand_text']}; font-weight: 700; font-size: .76rem; letter-spacing: .1em; text-transform: uppercase; }}
    .hero h1 {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 2.3rem; line-height: 1.05;
               margin: 4px 0 6px; padding: 0; color: {t['text1']}; }}
    .hero p {{ color: {t['text2']}; margin: 0 0 14px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .chip {{ display: inline-flex; gap: 6px; align-items: center; padding: 5px 11px; border-radius: 999px; font-size: .8rem;
            background: {t['card']}; border: 1px solid {t['border']}; color: {t['text2']}; }}
    .chip b {{ color: {t['text1']}; font-weight: 600; }}
    @media (max-width: 900px) {{ .hero .inner {{ max-width: 100%; }} .hero::after, .hero .knob, .hero .ab {{ display: none; }} }}

    /* verdict panel */
    .verdict {{ display: grid; grid-template-columns: auto 1fr; gap: 18px; align-items: start; border-radius: 20px;
               padding: 22px 24px; margin: 6px 0 16px; border: 1px solid {t['border']}; box-shadow: {t['shadow']}; }}
    .verdict.good {{ background: {t['good_bg']}; border-color: {t['good']}55; }}
    .verdict.warn {{ background: {t['warn_bg']}; border-color: {t['warn']}55; }}
    .verdict.bad {{ background: {t['bad_bg']}; border-color: {t['bad']}55; }}
    .verdict.neutral {{ background: {t['neutral_bg']}; }}
    .verdict .icon {{ width: 52px; height: 52px; border-radius: 16px; display: grid; place-items: center; font-size: 26px;
                     font-weight: 800; color: #fff; }}
    .verdict.good .icon {{ background: {t['good']}; }} .verdict.warn .icon {{ background: {t['warn']}; color: #1a1200; }}
    .verdict.bad .icon {{ background: {t['bad']}; }} .verdict.neutral .icon {{ background: {t['muted']}; }}
    .verdict .tag {{ font-size: .74rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }}
    .verdict.good .tag {{ color: {t['good']}; }} .verdict.warn .tag {{ color: {t['warn']}; }}
    .verdict.bad .tag {{ color: {t['bad']}; }} .verdict.neutral .tag {{ color: {t['muted']}; }}
    .verdict h2 {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 1.75rem; line-height: 1.12;
                  margin: 2px 0 6px; padding: 0; color: {t['text1']}; }}
    .verdict p {{ margin: 0 0 4px; color: {t['text2']}; }}
    .verdict p b {{ color: {t['text1']}; }}

    /* variant cards */
    .vcards {{ display: grid; grid-template-columns: repeat(var(--n, 3), minmax(0, 1fr)); gap: 12px; margin: 0 0 16px; }}
    @media (max-width: 900px) {{ .vcards {{ grid-template-columns: 1fr; }} }}
    .vcard {{ position: relative; background: {t['card']}; border: 1px solid {t['border']}; border-radius: 18px;
             padding: 16px 18px 14px; box-shadow: {t['shadow']}; overflow: hidden; }}
    .vcard::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }}
    .vcard .name {{ display: flex; align-items: center; gap: 8px; font-weight: 700; color: {t['text1']}; font-size: .95rem; }}
    .vcard .dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--c); flex: 0 0 10px; }}
    .vcard .role {{ margin-left: auto; font-size: .7rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
                   color: {t['muted']}; }}
    .vcard .rate {{ font-family: {MONO}; font-size: 2rem; font-weight: 700; color: {t['text1']}; margin: 8px 0 0; line-height: 1.1; }}
    .vcard .sub {{ color: {t['muted']}; font-size: .8rem; margin-bottom: 10px; }}
    .vcard .row {{ display: flex; justify-content: space-between; border-top: 1px solid {t['border']}; padding: 7px 0 0; margin-top: 7px;
                  font-size: .86rem; color: {t['text2']}; }}
    .vcard .row b {{ font-family: {MONO}; color: {t['text1']}; font-weight: 700; }}
    .pill {{ display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .74rem; font-weight: 700; }}
    .pill.good {{ background: {t['good_bg']}; color: {t['good']}; }} .pill.bad {{ background: {t['bad_bg']}; color: {t['bad']}; }}
    .pill.neutral {{ background: {t['neutral_bg']}; color: {t['muted']}; }}

    .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px; }}
    @media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 16px; padding: 14px 16px; box-shadow: {t['shadow']}; }}
    .kpi.accent {{ border-color: {t['brand']}; box-shadow: 0 0 0 1px {t['brand']} inset, {t['shadow']}; }}
    .kpi .label {{ color: {t['muted']}; font-size: .72rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; }}
    .kpi .value {{ font-family: {MONO}; color: {t['text1']}; font-size: 1.7rem; font-weight: 700; margin-top: 4px; line-height: 1.15;
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .kpi .sub {{ color: {t['text2']}; font-size: .82rem; margin-top: 3px; }}

    .section {{ display: flex; align-items: baseline; gap: 8px; margin: 2px 0 6px; flex-wrap: wrap; }}
    .section .t {{ font-weight: 700; font-size: 1.02rem; color: {t['text1']}; }}
    .section .d {{ color: {t['muted']}; font-size: .85rem; }}
    .brand {{ display: flex; align-items: center; gap: 10px; margin: -6px 0 8px; }}
    .brand .logo {{ width: 34px; height: 34px; border-radius: 10px; display: grid; grid-template-columns: 1fr 1fr; overflow: hidden;
                   box-shadow: 0 2px 10px {t['brand']}44; }}
    .brand .logo span {{ display: grid; place-items: center; color: #fff; font-weight: 800; font-size: 13px; }}
    .brand .n {{ font-family: 'Bricolage Grotesque', {FONT}; font-weight: 800; font-size: 1.15rem; color: {t['text1']}; line-height: 1.05; }}
    .brand .s {{ font-size: .74rem; color: {t['muted']}; }}
    div[data-testid="stTabs"] button[role="tab"] p {{ font-size: .93rem; font-weight: 600; }}
    div[data-testid="stVerticalBlock"] {{ border-radius: 18px; }}
    </style>""")


def _md_html(html: str) -> None:
    """Markdown ends an HTML block at a blank line, so drop blank lines before injecting raw HTML/CSS."""
    st.markdown("\n".join(line for line in html.splitlines() if line.strip()), unsafe_allow_html=True)


# ---------------------------------------------------------------- HTML pieces
def brand() -> None:
    t = tokens()
    a, b = t["series"][0], t["series"][1]
    st.markdown(f'<div class="brand"><div class="logo"><span style="background:{a}">A</span><span style="background:{b}">B</span>'
                '</div><div><div class="n">Lift Lab</div><div class="s">A/B test analyzer</div></div></div>',
                unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str, chips: list[tuple[str, str]]) -> None:
    chip_html = "".join(f'<span class="chip">{escape(k)} <b>{escape(v)}</b></span>' for k, v in chips)
    st.markdown(f'<div class="hero"><span class="ab a">A</span><span class="ab b">B</span><span class="knob">⇆</span>'
                f'<div class="inner"><div class="eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1>'
                f'<p>{escape(text)}</p><div class="chips">{chip_html}</div></div></div>', unsafe_allow_html=True)


ICONS = {"good": "✓", "warn": "!", "bad": "✕", "neutral": "≈"}


def verdict(kind: str, tag: str, headline: str, lines: list[str]) -> None:
    """lines may contain <b> tags; everything else is escaped by the caller."""
    body = "".join(f"<p>{line}</p>" for line in lines)
    st.markdown(f'<div class="verdict {kind}"><div class="icon" aria-hidden="true">{ICONS[kind]}</div><div>'
                f'<div class="tag">{escape(tag)}</div><h2>{escape(headline)}</h2>{body}</div></div>',
                unsafe_allow_html=True)


def variant_cards(cards: list[dict]) -> None:
    html = ""
    for c in cards:
        rows = "".join(f'<div class="row"><span>{escape(k)}</span>{v}</div>' for k, v in c["rows"])
        html += (f'<div class="vcard" style="--c:{c["color"]}"><div class="name"><span class="dot"></span>{escape(c["name"])}'
                 f'<span class="role">{escape(c["role"])}</span></div><div class="rate">{escape(c["rate"])}</div>'
                 f'<div class="sub">{escape(c["sub"])}</div>{rows}</div>')
    st.markdown(f'<div class="vcards" style="--n:{len(cards)}">{html}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    return (f'<div class="kpi{" accent" if accent else ""}"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>')


def kpi_row(cards: list[str]) -> None:
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def section(title: str, desc: str = "") -> None:
    d = f'<span class="d">{escape(desc)}</span>' if desc else ""
    st.markdown(f'<div class="section"><span class="t">{escape(title)}</span>{d}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "neutral") -> str:
    return f'<span class="pill {kind}">{escape(text)}</span>'


# ---------------------------------------------------------------- charts
def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    t = tokens()
    fig.update_layout(
        height=height, margin=dict(l=4, r=14, t=30 if legend else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=t["text2"], size=13), title=None,
        hoverlabel=dict(bgcolor=t["card"], bordercolor=t["border_solid"], font=dict(family=FONT, color=t["text1"])),
        showlegend=legend, legend=dict(orientation="h", x=0, y=1.12, font=dict(color=t["text2"]), title=None),
        barcornerradius=4, bargap=0.4,
    )
    axis = dict(automargin=True, gridcolor=t["grid"], linecolor=t["axis"], zeroline=False,
                tickfont=dict(color=t["muted"]), title=dict(font=dict(color=t["muted"])))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
