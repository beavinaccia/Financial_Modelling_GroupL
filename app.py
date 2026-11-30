"""
Streamlit app: Conservative ETF portfolio for young professionals
2270 Financial Modeling, Nova SBE - Group L

The user picks their own mix of shares, bonds and gold (plus rebalancing, trading cost,
benchmark and time period) and compares it with our strategy and a benchmark fund.

All calculations (data preparation, backtest, performance measures) are copied unchanged
from the group notebook, so "Our portfolio" reproduces the prospectus numbers.
"""

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# ========================================================================================
# 1. SETTINGS (same as the notebook)
# ========================================================================================
APP_NAME = "Conservative Starter Portfolio"     # change the name shown at the top here
GROUP = "Group L · 2270 Financial Modeling · Nova SBE"

START = "2011-10-01"
END = "2026-11-01"           # exclusive -> last full month is October 2026
RF_TICKER = "^IRX"           # 13-week US T-bill yield, % per year
PERIODS_PER_YEAR = 12

# Our strategy, exactly as in the prospectus
OUR_WEIGHTS = {"ACWI": 0.25, "ACWV": 0.15, "AGG": 0.35, "SHY": 0.15, "IAU": 0.10}
OUR_REBALANCE = "Q"
OUR_COST_BPS = 10.0

HOLDINGS = {  # ticker: (plain name, fund name, group)
    "ACWI": ("Global shares", "iShares MSCI ACWI", "Shares"),
    "ACWV": ("Calmer global shares", "iShares MSCI Global Min Vol Factor", "Shares"),
    "AGG": ("US bonds", "iShares Core US Aggregate Bond", "Bonds"),
    "SHY": ("Short-term Treasuries", "iShares 1-3 Year Treasury Bond", "Bonds"),
    "IAU": ("Gold", "iShares Gold Trust", "Gold"),
}
BENCHMARKS = {
    "AOM": "40/60 fund (AOM)",
    "AOK": "30/70 fund (AOK)",
    "ACWI": "100% global shares (ACWI)",
}
TICKERS = list(HOLDINGS) + [b for b in BENCHMARKS if b not in HOLDINGS]

# "Your mix" is set as shares / bonds / gold. Within each group the money is split
# in the same proportions as our strategy (shares 25:15, bonds 35:15).
PRESETS = {"Safer": (20, 70, 10), "Ours": (40, 50, 10), "Growth": (60, 30, 10)}
REBALANCE_OPTIONS = {"Every quarter": "Q", "Every month": "M", "Once a year": "A", "Never": "none"}
PERIODS = {"Since 2011": None, "10 years": 10, "5 years": 5}

INK, GREEN, GREY, MUTED = "#111111", "#0b9b74", "#b5b5b0", "#6b6b6b"


# ========================================================================================
# 2. DATA (notebook Part 1)
# ========================================================================================
def download_close(tickers, start, end, retries=3):
    """Download adjusted daily closing prices; one column per ticker."""
    for attempt in range(1, retries + 1):
        raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
        if not raw.empty:
            close = raw["Close"]
            if isinstance(close, pd.Series):
                close = close.to_frame(tickers[0])
            missing = [t for t in tickers if t not in close.columns or close[t].dropna().empty]
            if not missing:
                return close[tickers]
        time.sleep(5 * attempt)
    raise RuntimeError("Download from Yahoo Finance failed. Please reload the page in a minute.")


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_data():
    prices_daily = download_close(TICKERS, START, END)
    rf_daily = download_close([RF_TICKER], START, END)[RF_TICKER]
    prices_monthly = prices_daily.resample("ME").last()
    returns_monthly = prices_monthly.pct_change().iloc[1:]
    rf_monthly = (rf_daily.resample("ME").last() / 100 / 12).shift(1)   # known at start of month
    rf_monthly.name = "RF"
    return returns_monthly.join(rf_monthly, how="left").dropna()


# ========================================================================================
# 3. BACKTEST (notebook Part 2)
# ========================================================================================
def is_rebalance_month(date, freq):
    if freq == "M":
        return True
    if freq == "Q":
        return date.month in (3, 6, 9, 12)
    if freq == "A":
        return date.month == 12
    return False


def backtest(returns, target_weights, rebalance="Q", cost_bps=0.0):
    tickers = list(target_weights)
    target = pd.Series(target_weights, dtype=float)
    r = returns[tickers]
    cost_rate = cost_bps / 10_000
    w = target.copy()
    rows = []
    for date, r_t in r.iterrows():
        r_p = (w * r_t).sum()
        w_drift = w * (1 + r_t) / (1 + r_p)
        if is_rebalance_month(date, rebalance):
            turnover = (target - w_drift).abs().sum()
            cost = turnover * cost_rate
            w = target.copy()
        else:
            turnover, cost = 0.0, 0.0
            w = w_drift
        r_net = (1 + r_p) * (1 - cost) - 1
        rows.append({"Date": date, "Portfolio": r_net, "Turnover": turnover})
    return pd.DataFrame(rows).set_index("Date")


# ========================================================================================
# 4. PERFORMANCE MEASURES (notebook Part 3)
# ========================================================================================
def growth_of_one(returns):
    returns = returns.to_frame() if isinstance(returns, pd.Series) else returns
    growth = (1 + returns).cumprod()
    start = pd.DataFrame(1.0, index=[returns.index[0] - pd.offsets.MonthEnd(1)], columns=returns.columns)
    return pd.concat([start, growth])


def drawdowns(returns):
    g = growth_of_one(returns)
    return g / g.cummax() - 1


def capm_regression(r, b, rf):
    y, x = r - rf, b - rf
    beta = y.cov(x) / x.var()
    alpha = y.mean() - beta * x.mean()
    return {"alpha": alpha, "beta": beta}


def absolute_metrics(r, rf, periods=PERIODS_PER_YEAR):
    ex = r - rf
    years = len(r) / periods
    return {
        "Average return (per year)": r.mean() * periods,
        "Compound return (CAGR)": (1 + r).prod() ** (1 / years) - 1,
        "Volatility (per year)": r.std() * np.sqrt(periods),
        "Sharpe ratio": ex.mean() * periods / (ex.std() * np.sqrt(periods)),
        "Maximum drawdown": drawdowns(r).iloc[:, 0].min(),
    }


def relative_metrics(r, b, rf, periods=PERIODS_PER_YEAR):
    reg = capm_regression(r, b, rf)
    active = r - b
    te = active.std() * np.sqrt(periods)
    return {
        "Beta (not annualized)": reg["beta"],
        "Alpha (per year)": reg["alpha"] * periods,
        "Tracking error (per year)": te,
        "Information ratio": active.mean() * periods / te,
    }


def positive_years(r):
    yearly = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)
    full = r.groupby(r.index.year).size() == 12
    return int((yearly[full] > 0).sum()), int(full.sum())


def mix_to_weights(shares, bonds, gold):
    """Shares/bonds/gold (%) -> ETF weights, split like our strategy within each group."""
    total = shares + bonds + gold
    s, b, g = shares / total, bonds / total, gold / total
    w = {"ACWI": s * 25 / 40, "ACWV": s * 15 / 40, "AGG": b * 35 / 50, "SHY": b * 15 / 50, "IAU": g}
    return {k: v for k, v in w.items() if v > 0}


# ========================================================================================
# 5. PAGE STYLE (digital-bank look)
# ========================================================================================
st.set_page_config(page_title=APP_NAME, layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; letter-spacing: -0.01em; }
.stApp { background: #f4f4f2; }
/* Always light: the same colours on every laptop, even if the viewer uses dark mode */
html, body, .stApp { color-scheme: light; }
.stApp, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] details { color: #111111; }
.stApp [data-testid="stExpander"] details { background: #ffffff; }
header[data-testid="stHeader"] * { color: #111111; }
.stApp .st-key-mix [data-testid="stExpander"] details { background: #191919; }
.stApp .st-key-mix [data-testid="stExpander"] summary, .stApp .st-key-mix [data-testid="stWidgetLabel"],
.stApp .st-key-mix [data-testid="stMarkdownContainer"] { color: #e9e9e4; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1160px; padding-top: 1.5rem; }
.st-key-hero, .st-key-tiles > div > div, .st-key-holdings, .st-key-compare {
  background: #ffffff; border-radius: 20px; padding: 24px 26px;
}
.st-key-mix { background: #111111; border-radius: 20px; padding: 24px 24px; color: #ffffff; }
.st-key-mix p, .st-key-mix label, .st-key-mix span, .st-key-mix div { color: #e9e9e4; }
.st-key-mix [data-testid="stSelectbox"] [role="group"] { background: #262626 !important; border-color: #262626 !important; }
.st-key-mix [data-testid="stSelectbox"] input { color: #ffffff !important; -webkit-text-fill-color: #ffffff; }
.st-key-mix button { background: #262626 !important; border-color: #262626 !important; }
.st-key-mix button p, .st-key-mix button svg { color: #c9c9c4 !important; }
.st-key-mix button[aria-checked="true"] { background: #ffffff !important; border-color: #ffffff !important; }
.st-key-mix button[aria-checked="true"] p { color: #111111 !important; font-weight: 600; }
.st-key-mix details { border-color: #2e2e2e !important; background: #191919; }
.st-key-mix [data-testid="stSliderThumbValue"], .st-key-mix [data-testid="stSliderThumbValue"] * { color: #ffffff !important; }
.top { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-bottom: 8px; }
.brand { font-size: 22px; font-weight: 700; letter-spacing: -0.03em; }
.brand b { color: #0b9b74; }
.sub { font-size: 13px; color: #6b6b6b; }
.badge { font-size: 12px; font-weight: 600; color: #7a4b00; background: #fbf0d9; border-radius: 999px; padding: 5px 11px; }
.label { font-size: 13px; color: #6b6b6b; }
.big { font-size: 50px; font-weight: 700; letter-spacing: -0.04em; line-height: 1.1; }
.chip { font-size: 13px; font-weight: 600; color: #0b6b51; background: #e3f4ee; border-radius: 999px; padding: 5px 10px; margin-left: 10px; vertical-align: middle; }
.legend { font-size: 12px; color: #6b6b6b; display:flex; gap:16px; flex-wrap:wrap; }
.tile { background:#ffffff; border-radius:16px; padding:18px; }
.tile .v { font-size: 26px; font-weight: 700; margin-top: 4px; }
.tile .s { font-size: 12px; color: #6b6b6b; margin-top: 2px; }
.h { font-size: 15px; font-weight: 600; margin-bottom: 6px; }
.row { display:flex; align-items:center; gap:14px; padding:12px 0; border-top:1px solid #efefec; font-size:14px; }
.row .grow { flex:1; }
.row .muted { color:#6b6b6b; font-size:12px; }
.dot { width:40px; height:40px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:11px; font-weight:700; flex:none; }
.tbl { width:100%; border-collapse:collapse; font-size:14px; border:none !important; }
.tbl th, .tbl td, .tbl tr { border-left:none !important; border-right:none !important; border-bottom:none !important; background:transparent !important; }
.tbl th { border-top:none !important; }
.tbl th { text-align:right; font-size:12px; font-weight:600; color:#6b6b6b; padding:8px 0 8px 10px; }
.tbl th:first-child, .tbl td:first-child { text-align:left; padding-left:0; }
.tbl td { text-align:right; padding:11px 0 11px 10px; border-top:1px solid #efefec !important; }
.result { display:flex; justify-content:space-between; align-items:baseline; border-top:1px solid #2e2e2e; padding-top:14px; margin-top:6px; }
.result b { font-size: 20px; color: #5fd3ac !important; }
.foot { font-size: 12px; color: #6b6b6b; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

data = load_data()


def pct(v, d=1):
    return f"{v:.{d}%}".replace("-", "−")


def money(v):
    return f"${v:,.0f}"


# ========================================================================================
# 6. INPUTS ("Your mix" panel) - set first so the results can use them
# ========================================================================================
for key, val in zip(("shares", "bonds", "gold"), PRESETS["Growth"]):
    st.session_state.setdefault(key, val)
st.session_state.setdefault("preset", "Growth")


def apply_preset():
    choice = st.session_state.get("preset")
    if choice in PRESETS:
        st.session_state.shares, st.session_state.bonds, st.session_state.gold = PRESETS[choice]


# Header
st.markdown(f"""
<div class="top">
  <span class="brand">{APP_NAME}<b>.</b></span>
  <span class="badge">Hypothetical backtest · past performance does not guarantee future results</span>
</div>
<div class="sub">{GROUP} · companion app to our investor prospectus</div>
""", unsafe_allow_html=True)
st.write("")

left, right = st.columns([2, 1], gap="medium")

with right:
    with st.container(key="mix"):
        st.markdown("<div style='font-size:16px;font-weight:600'>Your mix</div>"
                    "<div style='font-size:13px;color:#a8a8a3'>Try a different split and compare it with ours</div>",
                    unsafe_allow_html=True)
        st.segmented_control("Start from", list(PRESETS), key="preset", on_change=apply_preset,
                             label_visibility="collapsed")
        shares = st.slider("Shares (%)", 0, 100, key="shares", step=5)
        bonds = st.slider("Bonds (%)", 0, 100, key="bonds", step=5)
        gold = st.slider("Gold (%)", 0, 100, key="gold", step=5)
        rebalance_label = st.selectbox("Rebalance", list(REBALANCE_OPTIONS))
        with st.expander("More settings"):
            cost_bps = st.slider("Trading cost (bps of amount traded)", 0, 50, 10, 5)
            bm = st.selectbox("Benchmark", list(BENCHMARKS), format_func=BENCHMARKS.get)
        result_slot = st.empty()

if shares + bonds + gold == 0:
    st.error("Your mix needs at least one asset above 0%.")
    st.stop()

# ========================================================================================
# 7. CALCULATIONS
# ========================================================================================
with left:
    hero = st.container(key="hero")
    with hero:
        head_slot = st.empty()
        period = st.segmented_control("Period", list(PERIODS), default="Since 2011",
                                      key="period", label_visibility="collapsed") or "Since 2011"
        chart_slot = st.empty()
years_back = PERIODS[period]
sample = data if years_back is None else data[data.index > data.index[-1] - pd.DateOffset(years=years_back)]
rf = sample["RF"]

your_weights = mix_to_weights(shares, bonds, gold)
ours = backtest(sample, OUR_WEIGHTS, OUR_REBALANCE, OUR_COST_BPS)["Portfolio"]
yours_bt = backtest(sample, your_weights, REBALANCE_OPTIONS[rebalance_label], cost_bps)
yours = yours_bt["Portfolio"]
bench = sample[bm]

series = {"Our portfolio": ours, "Your mix": yours, BENCHMARKS[bm]: bench}
absm = {k: absolute_metrics(v, rf) for k, v in series.items()}
relm = {k: relative_metrics(v, bench, rf) for k, v in [("Our portfolio", ours), ("Your mix", yours)]}
final_value = {k: 10_000 * (1 + v).prod() for k, v in series.items()}
start_txt, end_txt = f"{sample.index[0]:%b %Y}", f"{sample.index[-1]:%b %Y}"

total = shares + bonds + gold
note = "" if total == 100 else f"<div style='font-size:12px;color:#f5c26b'>Adds up to {total}%, rescaled to 100%</div>"
result_slot.markdown(f"{note}<div class='result'><span>Your $10,000 would be worth</span>"
                     f"<b>{money(final_value['Your mix'])}</b></div>", unsafe_allow_html=True)

# ========================================================================================
# 8. HERO: value + chart
# ========================================================================================
head_slot.markdown(f"""
<div class="label">$10,000 invested in our portfolio in {start_txt} would be worth today</div>
<div><span class="big">{money(final_value['Our portfolio'])}</span>
<span class="chip">{pct(absm['Our portfolio']['Average return (per year)'])} a year on average</span></div>
<div class="legend" style="margin-top:10px">
  <span><b style="color:{INK}">━</b> Our portfolio</span>
  <span><b style="color:{GREEN}">━</b> Your mix</span>
  <span><b style="color:{GREY}">┅</b> {BENCHMARKS[bm]}</span>
</div>""", unsafe_allow_html=True)

g = growth_of_one(pd.DataFrame(series))
long = g.reset_index(names="Date").melt("Date", var_name="Series", value_name="Value of $1")
order = list(series)
chart = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
    x=alt.X("Date:T", title=None, axis=alt.Axis(grid=False, format="%Y", labelColor=MUTED, domain=False, ticks=False)),
    y=alt.Y("Value of $1:Q", title=None, scale=alt.Scale(zero=False),
            axis=alt.Axis(gridColor="#efefec", labelColor=MUTED, domain=False, ticks=False, format=".1f")),
    color=alt.Color("Series:N", scale=alt.Scale(domain=order, range=[INK, GREEN, GREY]), legend=None),
    strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [4, 4]]), legend=None),
    tooltip=["Series", alt.Tooltip("Date:T", format="%b %Y"), alt.Tooltip("Value of $1:Q", format=".2f")],
).properties(height=300, background="#ffffff").configure_view(strokeWidth=0)
chart_slot.altair_chart(chart, width="stretch")

# ========================================================================================
# 9. TILES
# ========================================================================================
o, y = absm["Our portfolio"], absm["Your mix"]
po, no = positive_years(ours)
py_, _ = positive_years(yours)
tiles = [
    ("Ups and downs", pct(o["Volatility (per year)"]), f"Volatility per year · yours {pct(y['Volatility (per year)'])}"),
    ("Worst drop", pct(o["Maximum drawdown"]), f"Max drawdown · yours {pct(y['Maximum drawdown'])}"),
    ("Reward per risk", f"{o['Sharpe ratio']:.2f}", f"Sharpe ratio · yours {y['Sharpe ratio']:.2f}"),
    ("Positive years", f"{po} of {no}", f"Full calendar years · yours {py_} of {no}"),
]
st.write("")
cols = st.columns(4, gap="medium")
for c, (lab, val, sub) in zip(cols, tiles):
    c.markdown(f"<div class='tile'><div class='label'>{lab}</div><div class='v'>{val}</div>"
               f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)
st.write("")

# ========================================================================================
# 10. HOLDINGS + FULL COMPARISON
# ========================================================================================
c1, c2 = st.columns([1, 1.25], gap="medium")
DOT = {"Shares": ("#111111", "#ffffff"), "Bonds": ("#e3f4ee", "#0b6b51"), "Gold": ("#f6ecd2", "#7a5a00")}
with c1:
    with st.container(key="holdings"):
        rows = "".join(
            f"<div class='row'><div class='dot' style='background:{DOT[grp][0]};color:{DOT[grp][1]}'>{t}</div>"
            f"<div class='grow'><div style='font-weight:600'>{name}</div><div class='muted'>{fund}</div></div>"
            f"<div style='text-align:right'><b>{OUR_WEIGHTS[t]:.0%}</b>"
            f"<div class='muted'>yours {your_weights.get(t, 0):.0%}</div></div></div>"
            for t, (name, fund, grp) in HOLDINGS.items())
        st.markdown(f"<div class='h'>What you hold</div>{rows}", unsafe_allow_html=True)

with c2:
    with st.container(key="compare"):
        heads = ["Our portfolio", "Your mix", BENCHMARKS[bm]]
        body = ""
        for m in absm["Our portfolio"]:
            fmt = (lambda v: f"{v:.2f}") if m == "Sharpe ratio" else (lambda v: pct(v, 2))
            body += f"<tr><td>{m}</td>" + "".join(f"<td>{fmt(absm[h][m])}</td>" for h in heads) + "</tr>"
        for m in relm["Our portfolio"]:
            fmt = (lambda v: f"{v:.2f}") if m in ("Beta (not annualized)", "Information ratio") else (lambda v: pct(v, 2))
            body += (f"<tr><td>{m}</td><td>{fmt(relm['Our portfolio'][m])}</td>"
                     f"<td>{fmt(relm['Your mix'][m])}</td><td style='color:#6b6b6b'>–</td></tr>")
        st.markdown(f"<div class='h'>Compared with the {BENCHMARKS[bm]}</div>"
                    f"<div style='overflow-x:auto'><table class='tbl'><tr><th></th>"
                    + "".join(f"<th>{h}</th>" for h in heads) + f"</tr>{body}</table></div>",
                    unsafe_allow_html=True)

# ========================================================================================
# 11. HOW IT'S CALCULATED
# ========================================================================================
st.write("")
with st.expander("How it's calculated"):
    st.markdown(f"""
- **Data:** daily adjusted closing prices from Yahoo Finance (`yfinance` API), converted to monthly total
  returns (dividends and coupons reinvested), in USD. Period shown: {start_txt} to {end_txt} ({len(sample)} months).
- **Our portfolio:** 25% ACWI, 15% ACWV, 35% AGG, 15% SHY, 10% IAU, rebalanced every quarter, 10 bps
  trading cost on the amount traded. Identical to the prospectus and notebook.
- **Your mix:** shares are split ACWI:ACWV 25:15 and bonds AGG:SHY 35:15, as in our strategy; your
  rebalancing frequency and trading cost apply. A shorter period means investing at its start.
- **Risk-free rate:** 13-week US T-bill (^IRX), ÷100 ÷12, lagged one month, so only information
  available at the time is used.
- **Measures:** average return and alpha ×12; volatility and tracking error ×√12; Sharpe = average
  excess return ÷ volatility of excess returns; beta and alpha from an OLS regression of excess returns
  on the benchmark's excess returns; **beta is not annualized**; information ratio = average return
  difference ÷ tracking error.
- Weights are fixed in advance, so the backtest has no look-ahead. Past performance does not guarantee
  future results.
""")
st.markdown(f"<div class='foot'>Monthly total returns in USD · {start_txt} – {end_txt} · "
            "hypothetical backtest, not an offer or investment advice</div>", unsafe_allow_html=True)
