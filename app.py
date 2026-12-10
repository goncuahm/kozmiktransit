"""
Planetary Regression — Streamlit App
OLS + Logistic Regression on Transit-to-Transit Aspects

Changes vs v1:
  1. Ephemeris loaded from GitHub (no upload widget)
  2. Chart 1 fitted lines rebased to actual price at window start (same scale)
  3. User can choose Inner Planets (multiselect, default kept)
  4. User can choose Sign Planets (multiselect, default kept)
  5. Retrograde dummies (Retro Planets multiselect) — in BOTH the 12-sign and
     the 360-degree model, consistent with the stand-alone script and newsletter
  6. Feature timing: planet positions at the MIDPOINT of each return interval
     (previous close → this close, UT, per market), interpolated from the daily
     ephemeris computed at EPH_HOUR_UT (09:00 UT)
  7. Price repair (index re-basings such as BIST ÷100 in July 2020; zero closes)
  8. Crypto tickers: 7-day forecast calendar and 24:00 UTC close
  9. Sextiles, squares and trines are detected on BOTH sides (A ahead of B and
     B ahead of A); before, only one side was caught, so half were missing
 10. OLS without the "dummy trap": one reference sign / degree per planet is
     left out, so the coefficients stay finite and readable when slow planets
     are Sign Planets (before: constant ≈ -1e10, sign coefficients ≈ ±4e9)
 11. Chart scaling matched on 21-day moves (not daily), soft cap on every line,
     fitted history restarting on the actual price every 21 trading days,
     ±1 typical-move band, and an honest hold-out direction score
 12. Optional technicals: EWMA(10) and EWMA(20) distance of the previous close,
     with a side-by-side test (astro only / technicals only / astro + technicals)
"""

import warnings
import datetime
import io

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import yfinance as yf
import statsmodels.api as sm
import streamlit as st

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score, accuracy_score, balanced_accuracy_score,
)

warnings.filterwarnings("ignore")

# ── Ephemeris source — update this URL to match your GitHub repo ──────────────
EPHEMERIS_URL = (
    "https://raw.githubusercontent.com/goncuahm/kozmiktransit/"
    "main/planet_degrees.csv"
)

# ── Plot colours ──────────────────────────────────────────────────────────────
BG     = "#080818"
GOLD   = "#C8A84B"
TEAL   = "#00D4B4"
WHITE  = "#E8E8F4"
GREY   = "#2A2A4A"
ORANGE = "#FF8844"
GREEN  = "#44DD88"
RED    = "#FF4466"

# ── Planet universe ───────────────────────────────────────────────────────────
ALL_PLANETS_ORDERED = [
    "sun", "moon", "mercury", "venus", "mars",
    "jupiter", "saturn", "uranus", "neptune",
    "pluto", "true_node", "chiron",
]
DEFAULT_INNER = ["sun", "moon", "mercury", "venus", "mars"]
DEFAULT_SIGN  = ["moon","sun","mercury", "venus", "mars"]
DEFAULT_RETRO = ["mercury", "venus", "mars", "jupiter", "saturn",
                 "uranus", "neptune", "pluto", "chiron"]

# ── Feature timing (same convention as the stand-alone script / newsletter) ───
EPH_HOUR_UT = 9.0   # hour (UT) at which each planet_degrees.csv row is computed

EWMA_SPANS = (10, 20)   # technical indicators offered in the sidebar

ASPECTS   = [0, 60, 90, 120, 180]
ASP_NAMES = {0: "Conj" ,60: "Sext", 90: "Sqr", 120: "Trin", 180: "Opp"}
SIGNS     = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Planetary Regression",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Rajdhani:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Rajdhani', sans-serif;
        background-color: #080818;
        color: #E8E8F4;
    }
    .stApp { background-color: #080818; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg,#0d0d2e 0%,#080818 100%);
        border-right: 1px solid #2A2A4A;
    }
    h1, h2, h3 { font-family: 'Cinzel', serif; color: #C8A84B; }
    .stButton > button {
        background: linear-gradient(135deg,#C8A84B,#a07830);
        color: #080818; font-family:'Cinzel',serif;
        font-weight:700; border:none; border-radius:4px;
        padding:10px 28px; font-size:14px; letter-spacing:1px;
        width:100%;
    }
    .stButton > button:hover { opacity:.88; }
    .metric-card {
        background:#0d0d28; border:1px solid #2A2A4A;
        border-radius:6px; padding:16px 20px; margin:4px 0;
    }
    .metric-label { color:#888; font-size:12px; text-transform:uppercase; letter-spacing:1px; }
    .metric-value { color:#C8A84B; font-size:24px; font-family:'Cinzel',serif; font-weight:600; }
    .metric-sub   { color:#aaa; font-size:11px; }
    .forecast-box {
        background:#0d0d28; border:1px solid #C8A84B40;
        border-radius:6px; padding:16px 20px; margin:8px 0;
    }
    .up-signal   { color:#44DD88; font-weight:700; }
    .down-signal { color:#FF4466; font-weight:700; }
    hr.gold { border:none; border-top:1px solid #C8A84B40; margin:20px 0; }
    div[data-testid="stDataFrame"] { background:#0d0d28; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def angular_diff(lon_a, lon_b):
    d = (lon_a - lon_b) % 360
    return np.where(d > 180, d - 360, d)


def aspect_gap(lon_a, lon_b, asp):
    """Signed distance (degrees) of planet A from the EXACT aspect with planet B.
    0° and 180° have one exact point; 60°, 90° and 120° have two (B + asp and
    B - asp), and the nearer one is used, so both waxing and waning aspects are
    found. The sign convention is unchanged: gap = A - exact point."""
    g1 = angular_diff(lon_a, (lon_b + asp) % 360)
    if asp in (0, 180):
        return g1
    g2 = angular_diff(lon_a, (lon_b - asp) % 360)
    return np.where(np.abs(g1) <= np.abs(g2), g1, g2)


def valid_pairs(avail, inner_planets):
    """Planet pairs where at least one member is an inner planet."""
    planet_list = [p for p in ALL_PLANETS_ORDERED if p in avail]
    pairs, seen = [], set()
    for i, pa in enumerate(planet_list):
        for pb in planet_list[i + 1:]:
            if pa not in inner_planets and pb not in inner_planets:
                continue
            if (pa, pb) not in seen:
                seen.add((pa, pb))
                pairs.append((pa, pb))
    return pairs


def build_sign_dummies(eph_slice, feat_cols, sign_planets):
    for planet in sign_planets:
        if planet not in eph_slice.columns:
            continue
        lon      = eph_slice[planet].values.astype(float) % 360
        sign_idx = (lon // 30).astype(int)
        for s, sign in enumerate(SIGNS):
            feat_cols[f"{planet}_sign_{sign}"] = (sign_idx == s).astype(float)
    return feat_cols


def build_degree_dummies(eph_slice, feat_cols, sign_planets):
    """
    High-resolution alternative to build_sign_dummies: instead of one-hot
    encoding each Sign Planet into its 12 zodiac signs (30° each), this
    encodes its exact integer ecliptic degree (0-359°) as 360 separate
    one-hot dummy variables per planet. Same output shape/contract as
    build_sign_dummies (mutates and returns feat_cols) so it's a drop-in
    alternative wherever build_sign_dummies is called.
    """
    for planet in sign_planets:
        if planet not in eph_slice.columns:
            continue
        lon     = eph_slice[planet].values.astype(float) % 360
        deg_idx = np.floor(lon).astype(int) % 360
        for d in range(360):
            feat_cols[f"{planet}_deg_{d}"] = (deg_idx == d).astype(float)
    return feat_cols


def build_retro_dummies(eph_slice, feat_cols, retro_planets):
    """'{planet}_retro' = 1 if the planet's longitude is decreasing (retrograde)."""
    for planet in retro_planets:
        if planet not in eph_slice.columns:
            continue
        lon    = eph_slice[planet].values.astype(float) % 360
        motion = np.gradient(np.unwrap(lon, period=360))
        feat_cols[f"{planet}_retro"] = (motion < 0).astype(float)
    return feat_cols


def is_crypto_ticker(t):
    return t.upper().endswith(("-USD", "-USDT", "-EUR", "-BTC"))


def market_for(t):
    """(time zone, local close) used for feature timing."""
    if is_crypto_ticker(t):
        return dict(tz="UTC", close="24:00", crypto=True)       # Yahoo crypto bar ends 24:00 UTC
    if t.endswith(".IS"):
        return dict(tz="Europe/Istanbul", close="18:00", crypto=False)
    if t.endswith("=F"):
        return dict(tz="America/New_York", close="17:00", crypto=False)
    return dict(tz="America/New_York", close="16:00", crypto=False)


MKT          = dict(tz="America/New_York", close="16:00", crypto=False)  # set after sidebar
FEATURE_TIME = "midpoint"                                                # set after sidebar


def close_times_ut(date_index):
    hh, mm = map(int, MKT["close"].split(":"))
    local = (pd.DatetimeIndex(date_index).normalize()
             + pd.Timedelta(hours=hh, minutes=mm))
    return (local.tz_localize(MKT["tz"], nonexistent="shift_forward", ambiguous=False)
                 .tz_convert("UTC").tz_localize(None))


@st.cache_data(show_spinner=False)
def eph_interp_tables(eph):
    x = ((eph.index + pd.Timedelta(hours=EPH_HOUR_UT)).values
         .astype("datetime64[s]").astype(np.int64) / 86400.0)
    unw = {c: np.unwrap(eph[c].values.astype(float), period=360)
           for c in eph.columns if c in ALL_PLANETS_ORDERED}
    return x, unw


def eph_at(eph, date_index, first_prev=None):
    """Planet longitudes for date_index, read at the midpoint of each return
    interval (FEATURE_TIME='midpoint'), at the close ('close'), or the raw
    daily row ('date' = old behaviour)."""
    date_index = pd.DatetimeIndex(date_index)
    if FEATURE_TIME == "date":
        return eph.reindex(date_index, method="ffill")
    close_t = close_times_ut(date_index)
    if FEATURE_TIME == "close":
        t = close_t
    else:
        if first_prev is None:
            step = pd.Timedelta(days=1) if MKT["crypto"] else pd.tseries.offsets.BDay(1)
            first_prev = date_index[0] - step
        prev_t = close_times_ut(date_index[:-1].insert(0, pd.Timestamp(first_prev)))
        t = prev_t + (close_t - prev_t) / 2
    ex, unw = eph_interp_tables(eph)
    xq = t.values.astype("datetime64[s]").astype(np.int64) / 86400.0
    return pd.DataFrame({c: np.interp(xq, ex, u) % 360 for c, u in unw.items()},
                        index=date_index)


def fix_redenomination(df):
    """Rescale prices before an artificial jump (one-day ratio < 1/50 or > 50),
    e.g. BIST indices divided by 100 in July 2020 (same rule as the newsletter)."""
    ratio = df["Close"] / df["Close"].shift(1)
    for dt, r in ratio[(ratio < 0.02) | (ratio > 50)].items():
        factor = 10.0 ** round(np.log10(r))
        df.loc[df.index < dt, "Close"] = df.loc[df.index < dt, "Close"] * factor
    return df


def build_features(date_index, eph, orb_apply, orb_sep, inner_planets, sign_planets,
                    use_degree_dummies=False, retro_planets=(), first_prev=None):
    eph_al   = eph_at(eph, date_index, first_prev)
    avail    = [p for p in ALL_PLANETS_ORDERED if p in eph_al.columns]
    pairs    = valid_pairs(avail, inner_planets)
    all_used = sorted(set(p for pair in pairs for p in pair))
    lons     = {p: eph_al[p].values.astype(float) % 360 for p in all_used}
    motion   = {p: np.gradient(np.unwrap(lons[p], period=360)) for p in all_used}

    feat_cols = {}
    for pa, pb in pairs:
        rel_motion = motion[pa] - motion[pb]
        for asp in ASPECTS:
            gap     = aspect_gap(lons[pa], lons[pb], asp)
            abs_gap = np.abs(gap)
            applying   = (((rel_motion > 0) & (gap < 0)) |
                          ((rel_motion < 0) & (gap > 0)))
            separating = ~applying
            base = f"{pa}_T_{pb}__{asp}"
            feat_cols[f"{base}__apply"] = (applying   & (abs_gap <= orb_apply)).astype(float)
            feat_cols[f"{base}__sep"]   = (separating & (abs_gap <= orb_sep)).astype(float)

    if use_degree_dummies:
        feat_cols = build_degree_dummies(eph_al, feat_cols, sign_planets)
    else:
        feat_cols = build_sign_dummies(eph_al, feat_cols, sign_planets)
    feat_cols = build_retro_dummies(eph_al, feat_cols, retro_planets)

    feat_df = pd.DataFrame(feat_cols, index=date_index)
    feat_df = feat_df.loc[:, (feat_df > 0).any(axis=0)]
    return feat_df


def build_forecast_features(fut_dates, eph, feature_cols, orb_apply, orb_sep,
                             inner_planets, sign_planets, use_degree_dummies=False,
                             retro_planets=(), first_prev=None):
    """Same features as build_features (aspects, sign/degree, retro, same timing),
    aligned to the training columns."""
    fut_df = build_features(fut_dates, eph, orb_apply, orb_sep, inner_planets,
                            sign_planets, use_degree_dummies, retro_planets, first_prev)
    return fut_df.reindex(columns=feature_cols, fill_value=0.0).values


def fig_to_st(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=BG)
    buf.seek(0)
    return buf


def metric_html(label, value, sub=""):
    return (
        f"<div class='metric-card'>"
        f"<div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div>"
        f"<div class='metric-sub'>{sub}</div></div>"
    )


def make_logit():
    """L2-penalised logistic regression with C = 0.1, on any scikit-learn version.
    scikit-learn 1.10 removed `penalty=` (L2 is the default) and renamed C to
    alpha = 1/C; older versions do not know `alpha`. Same model either way."""
    common = dict(solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
    try:
        return LogisticRegression(alpha=1 / 0.1, **common)      # scikit-learn >= 1.10
    except TypeError:
        return LogisticRegression(C=0.1, **common)              # scikit-learn < 1.10

# ══════════════════════════════════════════════════════════════════════════════
#  OLS WITHOUT THE DUMMY TRAP
# ══════════════════════════════════════════════════════════════════════════════
class SafeOLS:
    """OLS with the same interface the app uses (params, pvalues, fittedvalues,
    predict), but without the 'dummy trap'.

    The 12 sign dummies (or 360 degree dummies) of one planet always add up to 1,
    exactly like the constant. A plain fit then lets the constant and those dummies
    take huge offsetting values (seen: constant -1e10, Saturn signs ±4e9). The
    in-sample fit looks the same, but the coefficient table is meaningless and a
    sign/degree the data never contained (later start date, long forecast, 360°
    mode) makes the forecast explode.

    Fix: per planet, the sign/degree seen most often is left out of the regression
    (reference). Afterwards each planet's effects are re-centred on their average
    and the constant absorbs the shift, so predictions are unchanged and every
    sign/degree coefficient reads as "this sign vs this planet's average sign".
    A sign never seen in training contributes 0 = the planet's average effect.
    p-values are those of the fit, i.e. versus the reference sign (NaN for it)."""

    def __init__(self, y, X_raw, names):
        names = list(names)
        groups = {}
        for j, c in enumerate(names):
            for tag in ("_sign_", "_deg_"):
                if tag in c:
                    groups.setdefault(c.split(tag)[0] + tag, []).append(j)
        cnt = (X_raw != 0).sum(axis=0)
        use = np.ones(X_raw.shape[1], dtype=bool)
        for idx in groups.values():
            idx = np.asarray(idx)
            use[idx[np.argmax(cnt[idx])]] = False          # reference category
        cols = np.where(use)[0]
        res = sm.OLS(y, np.hstack([np.ones((len(X_raw), 1)), X_raw[:, cols]])).fit()
        coef = np.zeros(X_raw.shape[1]); coef[cols] = np.asarray(res.params[1:])
        pval = np.full(X_raw.shape[1], np.nan); pval[cols] = np.asarray(res.pvalues[1:])
        const = float(res.params[0])
        for idx in groups.values():                         # re-centre each planet
            m = coef[idx].mean(); coef[idx] -= m; const += m
        self.params       = np.concatenate([[const], coef])
        self.pvalues      = np.concatenate([[float(res.pvalues[0])], pval])
        self.fittedvalues = self.predict(X_raw)
        self.res          = res

    def predict(self, X_raw):
        return self.params[0] + np.asarray(X_raw) @ self.params[1:]


# ══════════════════════════════════════════════════════════════════════════════
#  CHART SCALING
#  The model's predicted daily returns are tiny (R² ≈ 0.01-0.05), so they are
#  stretched before being drawn as a price. The old rule matched DAILY volatility.
#  With slow planets the predictions persist for weeks, so their sum over a month
#  is far larger than the daily match implies and the lines ran away from the
#  price. Matching the volatility of h-day MOVES fixes that automatically.
#  This is display only: metrics, next-3-days boxes and CSVs use the raw model.
# ══════════════════════════════════════════════════════════════════════════════
def _hsum_std(x, h):
    x = np.asarray(x, float)
    if h <= 1 or len(x) <= h + 5:
        return float(x.std())
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float((c[h:] - c[:-h]).std())


def compute_scaling(y_fit_full, y_actual_full, dates_index, h, months=12):
    start     = dates_index[-1] - pd.DateOffset(months=months)
    start_pos = int(np.where(dates_index >= start)[0][0])
    fit = np.asarray(y_fit_full[start_pos:][1:], float)
    act = np.asarray(y_actual_full[start_pos:][1:], float)
    base = float(fit.mean()); dev = fit - base
    s1_fit, s1_act = dev.std(), (act - act.mean()).std()
    sh_fit, sh_act = _hsum_std(dev, h), _hsum_std(act - act.mean(), h)
    scale_1d = s1_act / s1_fit if s1_fit > 1e-12 else 1.0
    scale    = sh_act / sh_fit if sh_fit > 1e-12 else scale_1d
    persist  = (sh_fit / (s1_fit * np.sqrt(h))) ** 2 if (s1_fit > 1e-12 and h > 1) else 1.0
    return dict(scale=float(scale), scale_1d=float(scale_1d), base=base,
                sigma=float(act.std()), persist=float(persist))


def soft_cap(cum_log, sigma, k):
    """Keep a cumulative log path inside ±k·sigma·√t (smooth tanh squeeze)."""
    cum_log = np.asarray(cum_log, float)
    if not k or k <= 0 or sigma <= 0:
        return cum_log
    lim = k * sigma * np.sqrt(np.arange(1, len(cum_log) + 1))
    return lim * np.tanh(cum_log / lim)


def scale_ols_forecast(step_returns, anchor_price, sc, k):
    """Model's deviation from its own last-12-month average, × h-day scale,
    summed from the last close, soft-capped. No invented trend."""
    dev = np.asarray(step_returns, float) - sc["base"]
    return anchor_price * np.exp(soft_cap(np.cumsum(dev * sc["scale"]), sc["sigma"], k))


def fitted_pieces(steps, actual_window, reanchor, k, sigma):
    """Fitted price line over a history window as pieces (i0, values).
    `steps` = per-day log moves for the window (len = len(actual_window) - 1).
    reanchor > 0: a new piece starts on the ACTUAL price every `reanchor` days and
    the market's average drift over the window is added. reanchor = 0: one line
    pinned to the first and last actual prices (old style)."""
    actual_window = np.asarray(actual_window, float)
    n = len(actual_window); steps = np.asarray(steps, float)
    drift = np.log(actual_window[-1] / actual_window[0]) / max(len(steps), 1)
    if not reanchor or reanchor <= 0:
        cum = soft_cap(np.cumsum(steps - steps.mean()), sigma, k)
        return [(0, actual_window[0] * np.exp(np.concatenate([[0.0], cum + drift * np.arange(1, n)])))]
    pieces = []
    for s0 in range(0, n - 1, reanchor):
        e0  = min(s0 + reanchor, n - 1)
        seg = steps[s0:e0]
        cum = soft_cap(np.cumsum(seg), sigma, k) + drift * np.arange(1, len(seg) + 1)
        pieces.append((s0, actual_window[s0] * np.exp(np.concatenate([[0.0], cum]))))
    return pieces


def plot_pieces(ax, dates_w, pieces, color, label, lw=1.5, alpha=0.85, zorder=4):
    for j, (i0, v) in enumerate(pieces):
        d = dates_w[i0:i0 + len(v)]
        ax.plot(d, v, color=color, lw=lw, alpha=alpha, zorder=zorder,
                label=label if j == 0 else None)
        if len(pieces) > 1:
            ax.scatter([d[0]], [v[0]], s=10, color=color, alpha=alpha, zorder=zorder)


def pieces_values(pieces):
    return np.concatenate([v for _, v in pieces]) if pieces else np.array([])


def range_band(anchor, n, sigma, k=1.0):
    t = np.sqrt(np.arange(1, n + 1))
    return anchor * np.exp(-k * sigma * t), anchor * np.exp(k * sigma * t)


def ylim_around_actual(actual, extra, anchor):
    """y-range built around the actual prices; model lines may widen it only
    moderately, so one wild line can't squash the price into a thin strip."""
    a_lo, a_hi = float(np.min(actual)), float(np.max(actual))
    span = max(a_hi - a_lo, anchor * 0.02)
    extra = np.asarray(extra, float); extra = extra[np.isfinite(extra)]
    lo = min(a_lo, extra.min()) if extra.size else a_lo
    hi = max(a_hi, extra.max()) if extra.size else a_hi
    lo = max(lo, a_lo - 0.75 * span); hi = min(hi, a_hi + 0.75 * span)
    pad = (hi - lo) * 0.12
    return lo - pad, hi + pad


def holdout_direction(pred_test, y_test, base, h):
    """Model fitted on the first 85 % predicts the last 15 % (unseen). In blocks of
    h days: did its swing (sum of predictions above/below its training average) have
    the same sign as the market's swing (return above/below the hold-out average)?"""
    pred_test = np.asarray(pred_test, float); y_test = np.asarray(y_test, float)
    mu = y_test.mean(); hits = []
    for s0 in range(0, len(y_test) - h + 1, h):
        m = (pred_test[s0:s0 + h] - base).sum(); a = (y_test[s0:s0 + h] - mu).sum()
        if abs(m) > 1e-12 and abs(a) > 1e-12:
            hits.append(np.sign(m) == np.sign(a))
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        "<h2 style='text-align:center;margin-bottom:4px'>🪐 Planetary</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h2 style='text-align:center;margin-top:0'>Regression</h2>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

    # ── Stock settings ────────────────────────────────────────────────────────
    st.markdown("### 📈 Stock Settings")
    ticker = st.text_input(
        "Stock Ticker", value="SI=F",
        help="Yahoo Finance ticker, e.g. GC=F, SI=F, AAPL, BTC-USD",
    )
    stock_name = st.text_input(
        "Display Name", value="Silver Futures",
        help="Used in chart titles and labels",
    )

    today       = datetime.date.today()
    default_end = today + datetime.timedelta(days=365)

    start_date = st.date_input(
        "Data Start Date", value=datetime.date(1987, 1, 1),
        min_value=datetime.date(1950, 1, 1), max_value=today,
    )
    forecast_end = st.date_input(
        "Forecast End Date", value=default_end,
        min_value=today + datetime.timedelta(days=1),
    )

    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

    # ── Orb settings ──────────────────────────────────────────────────────────
    st.markdown("### 🔭 Orb Settings")
    orb_apply = st.slider("Applying Orb (°)", min_value=0.5, max_value=6.0,
                          value=5.0, step=0.25)
    orb_sep   = st.slider("Separating Orb (°)", min_value=0.5, max_value=5.0,
                          value=1.0, step=0.25)

    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

    # ── Planet selection ──────────────────────────────────────────────────────
    st.markdown("### 🪐 Planet Selection")

    inner_planets = st.multiselect(
        "Inner Planets",
        options=ALL_PLANETS_ORDERED,
        default=DEFAULT_INNER,
        help=(
            "Aspect pairs are built so at least one planet is an Inner Planet. "
            "Controls which planets are treated as 'inner'."
        ),
    )
    if not inner_planets:
        st.warning("⚠ Select at least one inner planet — using defaults.")
        inner_planets = DEFAULT_INNER

    sign_planets = st.multiselect(
        "Sign Planets (zodiac dummies)",
        options=ALL_PLANETS_ORDERED,
        default=DEFAULT_SIGN,
        help="Zodiac-sign (or degree, see below) dummy features are built for these planets.",
    )

    retro_planets = st.multiselect(
        "Retro Planets (retrograde dummies)",
        options=[p for p in ALL_PLANETS_ORDERED if p not in ("sun", "moon")],
        default=DEFAULT_RETRO,
        help=("A 0/1 retrograde dummy is added for each selected planet, in both the "
              "12-sign and the 360° model. Leave empty for no retrograde features."),
    )

    feature_time = st.selectbox(
        "Feature timing",
        options=["midpoint", "close", "date"],
        index=0,
        help=("When the planets are read for each daily return. 'midpoint' (recommended): "
              "halfway between the previous close and this close, in UT, using the "
              "market's closing time. 'close': at this close. 'date': the raw daily "
              "ephemeris row (old behaviour)."),
    )

    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

    # ── Statistical controls ──────────────────────────────────────────────────
    st.markdown("### 📐 Statistical Controls")
    include_lag = st.checkbox(
        "Include yesterday's return (AR(1) baseline)",
        value=False,
        help=(
            "Adds yesterday's log RETURN as an extra feature (not yesterday's "
            "raw PRICE -- price levels trend over time and are non-stationary, "
            "which would risk spurious fits; returns are already close to "
            "stationary on their own, which is also why this app models "
            "returns rather than price levels in the first place). Checking "
            "this tests whether the astrology features add anything beyond a "
            "simple momentum/mean-reversion baseline. The forecast becomes an "
            "iterative (chained) day-by-day prediction when this is enabled, "
            "since each day's forecast then depends on the previous day's "
            "predicted return."
        ),
    )
    include_ewma = st.checkbox(
        f"Include technicals: EWMA({EWMA_SPANS[0]}) and EWMA({EWMA_SPANS[1]})",
        value=False,
        help=(
            "Adds two technical features: how far the PREVIOUS close is above or below "
            f"its {EWMA_SPANS[0]}-day and {EWMA_SPANS[1]}-day exponentially weighted moving "
            "average, as log(close / EWMA). Only information available before each "
            "day's return is used (no look-ahead). A 'Do technicals help?' table then "
            "compares astro only, technicals only and astro + technicals on the same "
            "hold-out data. The forecast is chained day by day, with the EWMAs updated "
            "from the predicted path."
        ),
    )

    use_degree_dummies = st.checkbox(
        "Use full 360° degree dummies for Sign Planets",
        value=False,
        help=(
            "Alternative model for the Sign Planets. Instead of one-hot "
            "encoding each Sign Planet into its 12 zodiac signs (30° each), "
            "this encodes its exact integer ecliptic degree (0-359°) as 360 "
            "separate one-hot dummy variables per planet -- e.g. 5 Sign "
            "Planets becomes 1,800 degree columns instead of 60 sign columns. "
            "This gives the model far more granular resolution on exactly "
            "where each Sign Planet sits, at the cost of a much larger, "
            "sparser feature matrix and a higher risk of overfitting. When "
            "checked, every chart, forecast, and table below is generated "
            "from this expanded 360°-per-planet model instead of the "
            "12-sign version."
        ),
    )

    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

    # ── Chart display (does not change the model) ─────────────────────────────
    with st.expander("🎨 Chart display", expanded=False):
        scale_horizon = st.slider(
            "Scale on N-day moves", min_value=1, max_value=63, value=21, step=1,
            help=("The model's tiny predicted returns are stretched so its N-day moves are "
                  "as large as the market's N-day moves (last 12 months). 21 ≈ one month "
                  "(recommended). 1 = old daily rule, which makes lines run away when slow "
                  "planets are in the model."),
        )
        max_move_sigma = st.slider(
            "Soft cap (typical moves)", min_value=0.0, max_value=4.0, value=2.5, step=0.25,
            help=("No OLS line may drift further than this many typical moves "
                  "(market volatility × √days) from its start. 0 = no cap."),
        )
        reanchor_days = st.slider(
            "Fitted line restarts every N days", min_value=0, max_value=63, value=21, step=1,
            help=("The fitted history restarts on the actual price every N trading days, "
                  "showing what the model would have drawn from each date. "
                  "0 = one continuous line pinned to both ends (old style)."),
        )

    st.markdown("<hr class='gold'/>", unsafe_allow_html=True)
    run_btn = st.button("⚡ Run Analysis")


MKT          = market_for(ticker.strip())
FEATURE_TIME = feature_time
FORECAST_FREQ = "D" if MKT["crypto"] else "B"


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<h1 style='text-align:center;letter-spacing:3px;margin-bottom:4px'>"
    "PLANETARY REGRESSION</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#888;font-size:14px;letter-spacing:2px'>"
    "OLS · LOGISTIC · TRANSIT-TO-TRANSIT ASPECTS</p>",
    unsafe_allow_html=True,
)
st.markdown("<hr class='gold'/>", unsafe_allow_html=True)

if not run_btn:
    st.markdown(
        """
        <div style='text-align:center;padding:60px 20px;color:#555'>
            <div style='font-size:64px;margin-bottom:16px'>🪐</div>
            <div style='font-family:Cinzel,serif;font-size:20px;color:#C8A84B;margin-bottom:12px'>
                Configure Settings &amp; Run Analysis
            </div>
            <div style='font-size:14px;line-height:2.0'>
                1. Set your stock ticker and display name<br>
                2. Choose data start date and forecast end date<br>
                3. Adjust applying / separating orb angles<br>
                4. Optionally customise Inner Planets and Sign Planets<br>
                5. Click <strong style='color:#C8A84B'>⚡ Run Analysis</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD EPHEMERIS FROM GITHUB
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_ephemeris(url: str) -> pd.DataFrame:
    df = pd.read_csv(url, index_col="date", parse_dates=True)
    return df

with st.spinner("Loading ephemeris from GitHub …"):
    try:
        eph = load_ephemeris(EPHEMERIS_URL)
        st.success(
            f"✓ Ephemeris loaded: {eph.shape[0]:,} rows, "
            f"{eph.shape[1]} planets  "
            f"({eph.index[0].date()} → {eph.index[-1].date()})"
        )
    except Exception as e:
        st.error(
            f"Could not load ephemeris from GitHub.\n\n"
            f"**Error:** {e}\n\n"
            f"**URL tried:** `{EPHEMERIS_URL}`\n\n"
            "Update `EPHEMERIS_URL` at the top of the script to point to your "
            "`planet_degrees.csv` raw file on GitHub."
        )
        st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#  DOWNLOAD STOCK DATA
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner(f"Downloading {ticker} from Yahoo Finance …"):
    try:
        stock_end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        raw = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=stock_end_str,
            progress=False,
            auto_adjust=False,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw["Close"]      = pd.to_numeric(raw["Close"], errors="coerce")
        raw               = raw[["Close"]].dropna()
        raw               = raw[raw["Close"] > 0]
        raw.index         = pd.to_datetime(raw.index).tz_localize(None)
        raw               = fix_redenomination(raw)
        raw["log_price"]  = np.log(raw["Close"])
        raw["log_return"] = raw["log_price"].diff()
        raw               = raw.dropna(subset=["log_return"])
        raw["direction"]  = np.sign(raw["log_return"]).astype(int)
        raw["direction"]  = raw["direction"].replace(0, 1)
        st.success(
            f"✓ {ticker} downloaded: {len(raw):,} trading days "
            f"({raw.index[0].date()} → {raw.index[-1].date()})"
        )
    except Exception as e:
        st.error(f"Failed to download {ticker}: {e}")
        st.stop()

price_df  = raw
dates_all = price_df.index
y_ret     = price_df["log_return"].values
y_dir     = price_df["direction"].values
close_all = price_df["Close"].values

_close_u, _y_u = close_all.copy(), y_ret.copy()   # untrimmed, for chained checks
_ewm = {}
# Technicals: EWMAs of the close. The feature for day t's return uses the close
# and the EWMA of day t-1 (known before the return happens).
ewma_last = {}
if include_ewma:
    _ewm = {n: pd.Series(close_all).ewm(span=n, adjust=False).mean().values for n in EWMA_SPANS}
    ewma_gap_full = {n: np.concatenate([[np.nan], np.log(close_all[:-1] / _ewm[n][:-1])])
                     for n in EWMA_SPANS}
    ewma_last = {n: float(_ewm[n][-1]) for n in EWMA_SPANS}   # state for the forecast

# When the AR(1) lag or the EWMA features are enabled, every array is trimmed by
# one row (day 0 has no prior day), done ONCE here so everything downstream
# (feature building, fitting, plotting, CSV export) stays aligned.
y_ret_lag, ewma_gap = None, {}
if include_lag or include_ewma:
    if include_lag:
        y_ret_lag = y_ret[:-1]
    if include_ewma:
        ewma_gap = {n: g[1:] for n, g in ewma_gap_full.items()}
    dates_all = dates_all[1:]
    y_ret     = y_ret[1:]
    y_dir     = y_dir[1:]
    close_all = close_all[1:]


# ══════════════════════════════════════════════════════════════════════════════
#  BUILD FEATURE MATRIX
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Building feature matrix …"):
    feat_all     = build_features(dates_all, eph, orb_apply, orb_sep,
                                  inner_planets, sign_planets, use_degree_dummies,
                                  retro_planets)
    feature_cols = feat_all.columns.tolist()   # astro-only columns (aspects + signs/degrees)
    n_avail      = len(feature_cols)
    pairs_used   = valid_pairs(
        [p for p in ALL_PLANETS_ORDERED if p in eph.columns], inner_planets
    )
    n_sign_cols  = sum(1 for c in feature_cols if "_sign_" in c or "_deg_" in c)
    n_retro_cols = sum(1 for c in feature_cols if c.endswith("_retro"))
    n_asp_cols   = n_avail - n_sign_cols - n_retro_cols
    X_astro_raw = feat_all.values

    # Lag column appended AFTER the astro columns, kept separate from
    # `feature_cols` (which build_forecast_features reindexes against) --
    # the forecast for this column is handled explicitly below via chaining,
    # not by build_forecast_features (which only knows how to compute
    # ephemeris-derived aspect/sign/degree features for future dates).
    extra_names, extra_cols = [], []
    if include_lag:
        extra_names.append("lag_return");   extra_cols.append(y_ret_lag)
    if include_ewma:
        for n in EWMA_SPANS:
            extra_names.append(f"ewma{n}_gap"); extra_cols.append(ewma_gap[n])
    X_raw = (np.hstack([X_astro_raw, np.column_stack(extra_cols)]) if extra_cols
             else X_astro_raw)
    X_con = np.hstack([np.ones((len(X_raw), 1)), X_raw])
    col_names_ols = ["const"] + feature_cols + extra_names

_dummy_label = "360° degree dummies" if use_degree_dummies else "12-sign dummies"
st.markdown(
    f"<div class='metric-card'><span class='metric-label'>Features built</span><br>"
    f"<span class='metric-value'>{n_avail}{' + 1 lag' if include_lag else ''}"
    f"{' + 2 EWMA' if include_ewma else ''}</span> "
    f"<span class='metric-sub'>"
    f"{n_asp_cols} aspect + {n_sign_cols} {_dummy_label} + {n_retro_cols} retro"
    f"{' + 1 AR(1) lag-return feature' if include_lag else ''}"
    f"{' + EWMA(' + str(EWMA_SPANS[0]) + ') & EWMA(' + str(EWMA_SPANS[1]) + ') gaps' if include_ewma else ''} · "
    f"{len(pairs_used)} planet pairs · "
    f"Apply {orb_apply}° / Sep {orb_sep}° · "
    f"Inner: {', '.join(inner_planets)} · "
    f"Sign: {', '.join(sign_planets) if sign_planets else 'none'} · "
    f"Timing: {FEATURE_TIME} (close {MKT['close']} {MKT['tz']})"
    f"</span></div>",
    unsafe_allow_html=True,
)
if use_degree_dummies and n_sign_cols > 500:
    st.caption(
        "⚠️ 360° degree-dummy mode is active with a large feature count. "
        "This model has far more parameters relative to the sample size and "
        "is more prone to overfitting than the 12-sign version — treat "
        "in-sample fit quality (R², accuracy) with extra caution."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  FIT FULL-SAMPLE MODELS
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Fitting OLS + Logistic on full sample …"):
    ols_full       = SafeOLS(y_ret, X_raw, col_names_ols[1:])     # no dummy trap
    y_fit_ols_full = np.asarray(ols_full.fittedvalues)

    # Hold-out check: fit on the first 85 %, predict the unseen last 15 %
    _n_tr      = int(len(y_ret) * 0.85)
    _ols_tr    = SafeOLS(y_ret[:_n_tr], X_raw[:_n_tr], col_names_ols[1:])
    _pred_te   = _ols_tr.predict(X_raw[_n_tr:])
    _dir_block = reanchor_days if reanchor_days > 0 else scale_horizon
    ols_ho_r   = float(np.corrcoef(_pred_te, y_ret[_n_tr:])[0, 1]) if np.std(_pred_te) > 0 else float("nan")

    sc_full   = StandardScaler()
    X_sc_full = sc_full.fit_transform(X_raw)
    log_full  = make_logit()
    log_full.fit(X_sc_full, y_dir)
    y_fit_log_full = log_full.predict(X_sc_full)

# ── Chained predictions (lag / EWMA features) ─────────────────────────────────
# With price-based features, a one-step prediction for day t uses the ACTUAL
# close of day t-1. Summed over a month that leaks the month's own price moves
# into the "prediction" (technicals-only scored 92 % monthly swings on pure noise).
# For anything multi-day (hold-out swings, fitted chart pieces) the model is
# therefore run forward from the actual state at the start of each block, feeding
# its own predictions back in — exactly how the forecast is made.
_names_all = col_names_ols[1:]
_all_idx   = list(range(len(_names_all)))


def chained_preds(model, idx, t0, length):
    rows = X_raw[t0:t0 + length][:, idx].copy()
    nv   = [_names_all[i] for i in idx]
    j_lag = nv.index("lag_return") if "lag_return" in nv else None
    j_ew  = {n: nv.index(f"ewma{n}_gap") for n in EWMA_SPANS if f"ewma{n}_gap" in nv}
    if j_lag is None and not j_ew:
        return model.predict(rows)
    lag, price = float(_y_u[t0]), float(_close_u[t0])        # state before trimmed row t0
    ew = {n: float(_ewm[n][t0]) for n in j_ew}
    out = np.empty(len(rows))
    for k in range(len(rows)):
        if j_lag is not None:
            rows[k, j_lag] = lag
        for n, j in j_ew.items():
            rows[k, j] = np.log(price / ew[n])
        pr = float(model.predict(rows[k:k + 1])[0]); out[k] = pr
        lag = pr; price *= np.exp(pr)
        ew = {n: (2.0 / (n + 1)) * price + (1 - 2.0 / (n + 1)) * ew[n] for n in ew}
    return out


def holdout_blocks(model, idx, base, blk):
    """Hold-out swing share with blocks predicted from their start (chained)."""
    y_te = y_ret[_n_tr:]; mu = y_te.mean(); hits = []
    for s0 in range(0, len(y_te) - blk + 1, blk):
        m = (chained_preds(model, idx, _n_tr + s0, blk) - base).sum()
        a = (y_te[s0:s0 + blk] - mu).sum()
        if abs(m) > 1e-12 and abs(a) > 1e-12:
            hits.append(np.sign(m) == np.sign(a))
    return (float(np.mean(hits)) if hits else float("nan")), len(hits)


def chained_window_steps(model, first_row, n_steps, reanchor):
    """Per-day model predictions for a chart window, restarted from the actual
    state at the start of every fitted piece (one chain if reanchor = 0)."""
    piece = reanchor if reanchor and reanchor > 0 else n_steps
    return np.concatenate([chained_preds(model, _all_idx, first_row + s0, min(piece, n_steps - s0))
                           for s0 in range(0, n_steps, piece)])


ols_ho_dir, ols_ho_n = holdout_blocks(_ols_tr, _all_idx, float(_ols_tr.fittedvalues.mean()),
                                      max(_dir_block, 1))

# ── Full-history cumulative paths (rebased to first close) ────────────────────
# Used unchanged in Plots 2, 3, 4 — only Plot 1 uses a rebased sub-window.
first_close    = close_all[0]
cumret_ols_fit = first_close * np.exp(np.cumsum(y_fit_ols_full))
log_step       = y_fit_log_full * np.abs(y_ret)
cumret_log_fit = first_close * np.exp(np.cumsum(log_step))
last_actual    = close_all[-1]
last_ols_fit   = cumret_ols_fit[-1]   # == last_actual (OLS w/ intercept); kept for the fitted CSV export
last_log_fit   = cumret_log_fit[-1]

ols_is_r2   = r2_score(y_ret, y_fit_ols_full)
log_is_acc  = accuracy_score(y_dir, y_fit_log_full)
log_is_bacc = balanced_accuracy_score(y_dir, y_fit_log_full)


# ══════════════════════════════════════════════════════════════════════════════
#  FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with st.spinner("Generating forecast …"):
    forecast_start = (dates_all[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    fut_dates      = pd.date_range(
        start=forecast_start,
        end=forecast_end.strftime("%Y-%m-%d"),
        freq=FORECAST_FREQ,
    )
    n_fut = len(fut_dates)

    # Astro-only forecast features (aspects + signs/degrees) -- same regardless
    # of whether the lag feature is on, since build_forecast_features only
    # knows how to compute ephemeris-derived features for future dates.
    X_fut = build_forecast_features(
        fut_dates, eph, feature_cols, orb_apply, orb_sep, inner_planets,
        sign_planets, use_degree_dummies, retro_planets, first_prev=dates_all[-1],
    )
    ols_params   = np.asarray(ols_full.params)
    mean_abs_ret = np.abs(y_ret).mean()

    if not (include_lag or include_ewma):
        # Original vectorized path -- unchanged.
        X_fut_con    = np.hstack([np.ones((n_fut, 1)), X_fut])
        y_fore_ols_r = X_fut_con @ ols_params
        fore_ols_cum = last_actual * np.exp(np.cumsum(y_fore_ols_r))

        X_fut_sc   = sc_full.transform(X_fut)
        y_fore_log = log_full.predict(X_fut_sc)
    else:
        # Chained (iterative) forecast: the lag input is the PREVIOUS day's
        # prediction, and the EWMAs are updated from the predicted price path,
        # so days are predicted in order, one at a time. Day 1 uses the last
        # actual return, close and EWMAs.
        def _extras(lag, price, ew):
            out = []
            if include_lag:
                out.append(lag)
            if include_ewma:
                out += [np.log(price / ew[n]) for n in EWMA_SPANS]
            return out

        def _step_ewma(ew, price):
            return {n: (2.0 / (n + 1)) * price + (1 - 2.0 / (n + 1)) * ew[n] for n in ew}

        y_fore_ols_r = np.zeros(n_fut)
        y_fore_log   = np.zeros(n_fut, dtype=int)

        lag, price, ew = y_ret[-1], float(last_actual), dict(ewma_last)
        for k in range(n_fut):
            x_row  = np.concatenate([[1.0], X_fut[k], _extras(lag, price, ew)])
            pred_r = float(ols_params @ x_row)
            y_fore_ols_r[k] = pred_r
            lag = pred_r; price *= np.exp(pred_r); ew = _step_ewma(ew, price)
        fore_ols_cum = last_actual * np.exp(np.cumsum(y_fore_ols_r))

        lag, price, ew = y_ret[-1], float(last_actual), dict(ewma_last)
        for k in range(n_fut):
            x_row    = np.concatenate([X_fut[k], _extras(lag, price, ew)])
            x_row_sc = sc_full.transform(x_row.reshape(1, -1))
            pred_dir = int(log_full.predict(x_row_sc)[0])
            y_fore_log[k] = pred_dir
            lag = pred_dir * mean_abs_ret  # proxy return magnitude, for chaining only
            price *= np.exp(lag); ew = _step_ewma(ew, price)

    fore_log_cum   = np.cumsum(y_fore_log)
    fore_log_price = last_actual * np.exp(np.cumsum(y_fore_log * mean_abs_ret))

n_up   = int((y_fore_log == 1).sum())
n_down = int((y_fore_log == -1).sum())

if include_lag:
    lag_idx = col_names_ols.index("lag_return")
    lag_coef = float(ols_full.params[lag_idx])
    lag_pval = float(ols_full.pvalues[lag_idx])
    st.caption(
        f"ℹ️ AR(1) lag-return coefficient: {lag_coef:+.4f} (p={lag_pval:.4f}). "
        f"Forecast is chained day-by-day since each day depends on the previous "
        f"day's prediction (slower than the no-lag path, especially for long "
        f"forecast horizons)."
    )
if include_ewma:
    _txt = " · ".join(
        f"EWMA({n}) gap {float(ols_full.params[col_names_ols.index(f'ewma{n}_gap')]):+.4f} "
        f"(p={float(ols_full.pvalues[col_names_ols.index(f'ewma{n}_gap')]):.4f})"
        for n in EWMA_SPANS)
    st.caption(f"ℹ️ OLS technical coefficients: {_txt}. Positive = momentum (above the "
               f"average → higher next return); negative = mean reversion.")



# ══════════════════════════════════════════════════════════════════════════════
#  OLS VOLATILITY SCALE (shared across Charts 1–3)
# ══════════════════════════════════════════════════════════════════════════════
# One scale factor from the trailing 12 months, matched on `scale_horizon`-day
# moves (see compute_scaling), used for the fitted history AND the forecast.
# Chart rendering only: the Model Summary metrics, the Next-3-Days boxes and
# the CSV downloads use the raw, unscaled model output.
ols_sc        = compute_scaling(y_fit_ols_full, y_ret, dates_all, scale_horizon)
ols_vol_scale = ols_sc["scale"]
sigma_daily   = ols_sc["sigma"]

# Full-horizon forecast, scaled — Charts 1–3 all slice into this same array.
fore_ols_cum_scaled = scale_ols_forecast(y_fore_ols_r, last_actual, ols_sc, max_move_sigma)


# ══════════════════════════════════════════════════════════════════════════════
#  METRICS ROW
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>📊 Model Summary</h2>", unsafe_allow_html=True)

chg_pct = (fore_ols_cum[-1] / last_actual - 1) * 100
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.markdown(metric_html("Last Price",        f"{last_actual:,.4f}",     f"{ticker} · {dates_all[-1].date()}"),    unsafe_allow_html=True)
c2.markdown(metric_html("OLS In-Sample R²",  f"{ols_is_r2:.4f}",
                        f"Hold-out r {ols_ho_r:+.3f} · {_dir_block}d swings right {ols_ho_dir:.0%} ({ols_ho_n})"),
            unsafe_allow_html=True)
c3.markdown(metric_html("Logit Accuracy",    f"{log_is_acc:.4f}",       f"BalAcc {log_is_bacc:.4f}"),             unsafe_allow_html=True)
c4.markdown(metric_html("OLS Forecast End",  f"{fore_ols_cum[-1]:,.4f}", f"{chg_pct:+.2f}% vs last"),            unsafe_allow_html=True)
c5.markdown(metric_html("Up Days (Logit)",   f"{n_up}",                  f"{n_up/n_fut*100:.1f}% of {n_fut}d"),  unsafe_allow_html=True)
c6.markdown(metric_html("Down Days (Logit)", f"{n_down}",                f"{n_down/n_fut*100:.1f}% of {n_fut}d"),unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DO TECHNICALS HELP?  (only when the EWMA option is on)
#  Same data, same 85 % / 15 % split, three feature sets side by side.
# ══════════════════════════════════════════════════════════════════════════════
if include_ewma:
    from scipy import stats as _stats
    st.markdown("---")
    st.markdown("<h2>🧪 Do Technicals Help?</h2>", unsafe_allow_html=True)

    _names    = _names_all
    _tech_idx = [_names.index(f"ewma{n}_gap") for n in EWMA_SPANS]
    _lag_idx  = [_names.index("lag_return")] if include_lag else []
    _astro    = list(range(len(feature_cols)))
    _variants = [("Astro only",          _astro + _lag_idx),
                 ("Technicals only",     _tech_idx + _lag_idx),
                 ("Astro + technicals",  list(range(len(_names))))]
    _y_te, _d_te = y_ret[_n_tr:], y_dir[_n_tr:]
    _blk = max(_dir_block, 1)

    with st.spinner("Comparing astro / technicals / both on the same hold-out data …"):
        _rows, _fits = [], {}
        for _lab, _idx in _variants:
            _Xv = X_raw[:, _idx]; _nv = [_names[i] for i in _idx]
            _full = SafeOLS(y_ret, _Xv, _nv)
            _tr   = SafeOLS(y_ret[:_n_tr], _Xv[:_n_tr], _nv)
            _pr   = _tr.predict(_Xv[_n_tr:])
            _r2in = r2_score(y_ret, _full.fittedvalues)
            _k    = float(_full.res.df_model)
            _n    = len(y_ret)
            _adj  = 1 - (1 - _r2in) * (_n - 1) / max(_n - _k - 1, 1)
            _hor  = float(np.corrcoef(_pr, _y_te)[0, 1]) if np.std(_pr) > 0 else float("nan")
            _hdir, _hn = holdout_blocks(_tr, _idx, float(_tr.fittedvalues.mean()), _blk)
            _sc = StandardScaler().fit(_Xv[:_n_tr])
            _lg = make_logit().fit(_sc.transform(_Xv[:_n_tr]), y_dir[:_n_tr])
            _lb = balanced_accuracy_score(_d_te, _lg.predict(_sc.transform(_Xv[_n_tr:])))
            _fits[_lab] = _full
            _rows.append({
                "Model":                   _lab,
                "Features":                len(_idx),
                "In-sample R²":            _r2in,
                "Adj. R²":                 _adj,
                "Hold-out R²":             r2_score(_y_te, _pr),
                "Hold-out r":              _hor,
                f"Hold-out {_blk}d swings": _hdir,
                "Logit hold-out BalAcc":   _lb,
            })
        _cmp = pd.DataFrame(_rows)

        # Joint F-test: do the two EWMA terms add anything to the astro model (in-sample)?
        _u, _r = _fits["Astro + technicals"].res, _fits["Astro only"].res
        _q     = len(EWMA_SPANS)
        _F     = ((_r.ssr - _u.ssr) / _q) / (_u.ssr / _u.df_resid)
        _pF    = float(_stats.f.sf(_F, _q, _u.df_resid))

    st.dataframe(
        _cmp.style.format({
            "In-sample R²": "{:.4f}", "Adj. R²": "{:+.4f}", "Hold-out R²": "{:+.4f}",
            "Hold-out r": "{:+.4f}", f"Hold-out {_blk}d swings": "{:.0%}",
            "Logit hold-out BalAcc": "{:.3f}",
        }),
        width="stretch", hide_index=True,
    )
    _n_te   = len(_y_te)
    _r_band = 2 / np.sqrt(_n_te)
    _sw_band = 1 / np.sqrt(max(_hn, 1))
    _d_r    = _rows[2]["Hold-out r"] - _rows[0]["Hold-out r"]
    _d_ba   = _rows[2]["Logit hold-out BalAcc"] - _rows[0]["Logit hold-out BalAcc"]
    _tech_r = _rows[1]["Hold-out r"]
    if _tech_r > _r_band and _d_r > 0:
        _verdict = (f"✅ Technicals add real hold-out skill: on their own they reach r = {_tech_r:+.3f} "
                    f"(noise ±{_r_band:.3f}), and adding them to astro raises hold-out r by {_d_r:+.3f}.")
    elif _d_r > 0 and _d_ba >= 0:
        _verdict = "➖ Technicals improve the hold-out fit a little, but not beyond noise."
    elif _d_r < 0 and _d_ba < 0:
        _verdict = "❌ Adding technicals makes the hold-out fit worse."
    else:
        _verdict = "➖ No real difference on the hold-out data."
    st.markdown(
        f"<div class='forecast-box'><b>{_verdict}</b><br>"
        f"<span class='metric-sub'>Hold-out r: astro + technicals {_rows[2]['Hold-out r']:+.4f} vs "
        f"astro only {_rows[0]['Hold-out r']:+.4f} (difference {_d_r:+.4f}); technicals alone "
        f"{_tech_r:+.4f}. A single r within ±{_r_band:.3f} is noise for {_n_te} hold-out days. "
        f"Logit balanced accuracy change "
        f"{_d_ba:+.3f}. Joint F-test of the two EWMA terms in the full-sample OLS: "
        f"F = {_F:.2f}, p = {_pF:.4f} (in-sample).</span></div>",
        unsafe_allow_html=True,
    )
    st.caption("How to read: in-sample R² always rises when features are added, so judge by the "
               "hold-out columns (model fitted on the first 85 %, tested on the unseen last 15 %). "
               f"Hold-out R² is usually ≤ 0 for daily returns; hold-out r and the {_blk}-day swing "
               f"share (50 % = coin toss, ±{100*_sw_band:.0f} pts is noise) are the fairer measures. "
               "Every chart and table below uses the model with the boxes you ticked.")


# ══════════════════════════════════════════════════════════════════════════════
#  NEXT 3 DAYS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>📅 Next 3 Trading Days Forecast</h2>", unsafe_allow_html=True)

cols = st.columns(3)
for k in range(min(3, n_fut)):
    o_ret  = y_fore_ols_r[k] * 100
    o_cum  = fore_ols_cum[k]
    l_sig  = y_fore_log[k]
    o_dir  = "▲ UP" if y_fore_ols_r[k] > 0 else "▼ DOWN"
    l_dir  = "▲ UP" if l_sig == 1 else "▼ DOWN"
    o_cls  = "up-signal" if y_fore_ols_r[k] > 0 else "down-signal"
    l_cls  = "up-signal" if l_sig == 1 else "down-signal"
    cons   = "CONSENSUS" if o_dir == l_dir else "SPLIT"
    cons_c = "#44DD88" if cons == "CONSENSUS" else "#FF8844"
    with cols[k]:
        st.markdown(
            f"""<div class='forecast-box'>
            <div style='color:#888;font-size:11px;text-transform:uppercase;letter-spacing:1px'>Day +{k+1}</div>
            <div style='font-family:Cinzel,serif;font-size:15px;color:#C8A84B;margin:4px 0'>{fut_dates[k].strftime('%B %d, %Y')}</div>
            <div style='font-size:20px;font-weight:700;margin:8px 0'>
                <span style='color:{cons_c}'>{cons}</span>
            </div>
            <div style='margin:6px 0'>
                <span style='color:#888;font-size:12px'>OLS → </span>
                <span class='{o_cls}' style='font-size:15px'>{o_dir}</span>
                <span style='color:#aaa;font-size:12px'> ({o_ret:+.4f}%)</span>
            </div>
            <div style='margin:6px 0'>
                <span style='color:#888;font-size:12px'>Logit → </span>
                <span class='{l_cls}' style='font-size:15px'>{l_dir}</span>
            </div>
            <div style='margin-top:10px;padding-top:10px;border-top:1px solid #2A2A4A'>
                <span style='color:#888;font-size:11px'>OLS cum. price: </span>
                <span style='color:#C8A84B;font-size:13px'>{o_cum:,.4f}</span>
            </div>
            </div>""",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 — Last 12M fitted + 3-Month forecast
#
#  FIX: Both fitted series are rebased so they START at the actual price at
#  the beginning of the 12-month window, making all three lines directly
#  comparable on the same price scale.
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>📈 Chart 1 — Last 12 Months + 3-Month Forecast</h2>", unsafe_allow_html=True)

TRADING_MONTH   = 63
last_year_start = dates_all[-1] - pd.DateOffset(months=12)
mask_ly         = dates_all >= last_year_start
dates_ly        = dates_all[mask_ly]
actual_ly       = close_all[mask_ly]

# Integer position of window start in the full arrays
window_start_pos = int(np.where(mask_ly)[0][0])
n_ly             = len(actual_ly)

# OLS fitted: model swings around its own average × the shared scale, drawn in
# pieces that restart on the actual price every `reanchor_days` trading days.
ols_steps_ly = (chained_window_steps(ols_full, window_start_pos + 1, n_ly - 1, reanchor_days)
                - ols_sc["base"]) * ols_vol_scale
ols_fit_ly   = fitted_pieces(ols_steps_ly, actual_ly, reanchor_days, max_move_sigma, sigma_daily)

# Logistic: signed |actual return| steps (in-sample), same restarts
log_steps_ly = (y_fit_log_full[window_start_pos:] * np.abs(y_ret[window_start_pos:]))[1:]
log_steps_ly = log_steps_ly - log_steps_ly.mean()
log_fit_ly   = fitted_pieces(log_steps_ly, actual_ly, reanchor_days, 0, sigma_daily)

fore_dates_3m = fut_dates[:TRADING_MONTH]
fore_ols_3m   = fore_ols_cum_scaled[:TRADING_MONTH]   # same scale as the fitted line above
fore_log_3m   = fore_log_price[:TRADING_MONTH]
band_3m       = list(range_band(last_actual, len(fore_dates_3m), sigma_daily)) if len(fore_dates_3m) else []

restart_txt = (f"restarts every {reanchor_days}d" if reanchor_days > 0 else "anchored to start & end")

fig1, ax = plt.subplots(figsize=(18, 6), facecolor=BG)
ax.set_facecolor("#0D0D28")
for sp in ax.spines.values(): sp.set_color(GREY)
ax.tick_params(colors=WHITE, labelsize=8)

ax.plot(dates_ly, actual_ly,  color=TEAL,   lw=2.5, zorder=6,
        label=f"Actual {stock_name}")
plot_pieces(ax, dates_ly, ols_fit_ly, ORANGE,
            f"OLS fitted (×{ols_vol_scale:,.2f} on {scale_horizon}d moves, {restart_txt})")
plot_pieces(ax, dates_ly, log_fit_ly, GREEN,
            f"Logistic fitted ({restart_txt})")

lo1, hi1 = ylim_around_actual(
    actual_ly,
    np.concatenate([pieces_values(ols_fit_ly), pieces_values(log_fit_ly),
                    fore_ols_3m, fore_log_3m] + band_3m),
    last_actual)

if len(fore_dates_3m):
    ax.axvline(dates_ly[-1], color=GOLD, lw=1.5, ls=":", alpha=0.9, zorder=5)
    ax.text(dates_ly[-1], hi1 - (hi1 - lo1) * 0.02, "  Forecast→",
            color=GOLD, fontsize=8, va="top", fontweight="bold")
    ax.axvspan(fore_dates_3m[0], fore_dates_3m[-1], alpha=0.06, color=GOLD, zorder=1)
    ax.fill_between(fore_dates_3m, band_3m[0], band_3m[1], color=TEAL, alpha=0.08, zorder=1,
                    label="±1 typical move (market volatility)")

    # forecasts start from the last close
    ax.plot([dates_ly[-1], fore_dates_3m[0]], [last_actual, fore_ols_3m[0]],
            color=ORANGE, lw=1.2, alpha=0.7, zorder=4)
    ax.plot(fore_dates_3m, fore_ols_3m, color=ORANGE, lw=2.0, ls="--", zorder=5,
            label=(f"OLS 3M scaled  end={fore_ols_3m[-1]:,.4f}  "
                   f"({(fore_ols_3m[-1]/last_actual-1)*100:+.1f}%)"))
    ax.scatter([fore_dates_3m[-1]], [fore_ols_3m[-1]], color=ORANGE, s=60, zorder=8)
    ax.annotate(f"{fore_ols_3m[-1]:,.4f}",
                xy=(fore_dates_3m[-1], fore_ols_3m[-1]),
                xytext=(8, 4), textcoords="offset points",
                color=ORANGE, fontsize=8, fontweight="bold")

    ax.plot([dates_ly[-1], fore_dates_3m[0]], [last_actual, fore_log_3m[0]],
            color=GREEN, lw=1.2, alpha=0.7, zorder=4)
    ax.plot(fore_dates_3m, fore_log_3m, color=GREEN, lw=2.0, ls="--", zorder=5,
            label=(f"Logistic 3M  end={fore_log_3m[-1]:,.4f}  "
                   f"({(fore_log_3m[-1]/last_actual-1)*100:+.1f}%)"))
    ax.scatter([fore_dates_3m[-1]], [fore_log_3m[-1]], color=GREEN, s=60, zorder=8)
    ax.annotate(f"{fore_log_3m[-1]:,.4f}",
                xy=(fore_dates_3m[-1], fore_log_3m[-1]),
                xytext=(8, -14), textcoords="offset points",
                color=GREEN, fontsize=8, fontweight="bold")

ax.set_ylim(lo1, hi1)
ax.scatter([dates_ly[-1]], [last_actual], color=TEAL, s=70, zorder=8,
           label=f"Last actual: {last_actual:,.4f}")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)
ax.set_ylabel("Price Level", color=WHITE, fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.2f}"))
ax.set_title(
    f"{stock_name} ({ticker}) — Last 12M Fitted + 3-Month Forecast  (OLS & Logistic)\n"
    f"Hold-out {_dir_block}d swings right {ols_ho_dir:.0%} (50% = coin toss) · "
    f"Pairs: {len(pairs_used)}  ·  Features: {n_avail}  ·  "
    f"Orb: apply={orb_apply}°/sep={orb_sep}°",
    color=GOLD, fontsize=11, fontweight="bold",
)
ax.legend(fontsize=8, facecolor="#1A1A38", labelcolor=WHITE, loc="upper left", ncol=2)
fig1.tight_layout()
st.image(fig_to_st(fig1), width="stretch")
plt.close(fig1)
if ols_sc["persist"] > 2:
    st.caption(f"ℹ️ The OLS predictions persist for weeks (persistence {ols_sc['persist']:.1f}; "
               f"1 = none) — slow-planet terms dominate. Scale ×{ols_vol_scale:.2f} on "
               f"{scale_horizon}-day moves (the old daily rule would use ×{ols_sc['scale_1d']:.2f}).")


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 — 90-day peaks & troughs
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>🔍 Chart 2 — 90-Day OLS Forecast (Peaks & Troughs)</h2>", unsafe_allow_html=True)

FORECAST_DAYS = 90
fore_dates_90 = fut_dates[:FORECAST_DAYS]
fore_ols_90   = fore_ols_cum_scaled[:FORECAST_DAYS]   # same vol_scale as Chart 1

last_6m_start = dates_all[-1] - pd.DateOffset(months=6)
mask_6m       = dates_all >= last_6m_start
dates_6m      = dates_all[mask_6m]
actual_6m     = close_all[mask_6m]

# Same construction as Chart 1's fitted line, on this 6-month window.
window_start_pos_6m = int(np.where(mask_6m)[0][0])
ols_steps_6m        = (chained_window_steps(ols_full, window_start_pos_6m + 1, len(actual_6m) - 1,
                                             reanchor_days) - ols_sc["base"]) * ols_vol_scale
ols_fit_6m          = fitted_pieces(ols_steps_6m, actual_6m, reanchor_days, max_move_sigma, sigma_daily)

peak_idx, trough_idx = [], []
if len(fore_ols_90) >= 7:
    W_pt = 3
    for i in range(W_pt, len(fore_ols_90) - W_pt):
        w = fore_ols_90[i - W_pt:i + W_pt + 1]
        if (fore_ols_90[i] == w.max()
                and fore_ols_90[i] > fore_ols_90[i - 1]
                and fore_ols_90[i] > fore_ols_90[i + 1]):
            peak_idx.append(i)
        if (fore_ols_90[i] == w.min()
                and fore_ols_90[i] < fore_ols_90[i - 1]
                and fore_ols_90[i] < fore_ols_90[i + 1]):
            trough_idx.append(i)
    ai = int(np.argmax(fore_ols_90)); ni = int(np.argmin(fore_ols_90))
    if ai not in peak_idx:   peak_idx.append(ai)
    if ni not in trough_idx: trough_idx.append(ni)
    peak_idx   = sorted(set(peak_idx))
    trough_idx = sorted(set(trough_idx))

fig2, ax = plt.subplots(figsize=(20, 7), facecolor=BG)
ax.set_facecolor("#0D0D28")
for sp in ax.spines.values(): sp.set_color(GREY)
ax.tick_params(colors=WHITE, labelsize=8.5)

ax.plot(dates_6m, actual_6m,  color=TEAL,   lw=2.5, zorder=6, label=f"Actual {stock_name} (6M)")
plot_pieces(ax, dates_6m, ols_fit_6m, ORANGE,
            f"OLS fitted (×{ols_vol_scale:,.2f} on {scale_horizon}d moves, {restart_txt})",
            lw=1.4, alpha=0.80)

if len(fore_dates_90):
    ax.axvline(fore_dates_90[0], color=GOLD, lw=2.0, ls=":", alpha=0.95, zorder=5)
    ax.axvspan(fore_dates_90[0], fore_dates_90[-1], alpha=0.07, color=GOLD, zorder=1)
    band_90 = range_band(last_actual, len(fore_dates_90), sigma_daily)
    ax.fill_between(fore_dates_90, band_90[0], band_90[1], color=TEAL, alpha=0.08, zorder=1,
                    label="±1 typical move (market volatility)")
    ax.plot([dates_6m[-1], fore_dates_90[0]], [last_actual, fore_ols_90[0]],
            color=ORANGE, lw=1.2, alpha=0.7, zorder=4)
    ax.plot(fore_dates_90, fore_ols_90, color=ORANGE, lw=2.4, ls="--", zorder=5,
            label=(f"OLS {FORECAST_DAYS}d scaled  end={fore_ols_90[-1]:,.4f}  "
                   f"({(fore_ols_90[-1]/last_actual-1)*100:+.2f}%)"))

    y_min_ax, y_max_ax = ylim_around_actual(
        actual_6m, np.concatenate([pieces_values(ols_fit_6m), fore_ols_90, *band_90]), last_actual)
    _edge = (y_max_ax - y_min_ax) * 0.012
    lyt = y_max_ax - _edge; lyb = y_min_ax + _edge

    for i in peak_idx:
        d = fore_dates_90[i]; v = fore_ols_90[i]
        ax.axvline(d, color="#FF4466", lw=1.3, ls="--", alpha=0.85, zorder=6)
        ax.scatter([d], [v], color="#FF4466", s=55, zorder=8, marker="^")
        ax.text(d, lyt, f"  ▲ {d.strftime('%b %d')}\n  {v:,.2f}",
                color="#FF8899", fontsize=7.5, va="top", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#1a0010",
                          edgecolor="#FF4466", alpha=0.85))

    for i in trough_idx:
        d = fore_dates_90[i]; v = fore_ols_90[i]
        ax.axvline(d, color="#44FF88", lw=1.3, ls="--", alpha=0.85, zorder=6)
        ax.scatter([d], [v], color="#44FF88", s=55, zorder=8, marker="v")
        ax.text(d, lyb, f"  ▼ {d.strftime('%b %d')}\n  {v:,.2f}",
                color="#88FFAA", fontsize=7.5, va="bottom", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#001a0a",
                          edgecolor="#44FF88", alpha=0.85))

    ax.set_ylim(y_min_ax, y_max_ax)

ax.scatter([dates_6m[-1]], [last_actual], color=TEAL, s=80, zorder=8,
           label=f"Last: {last_actual:,.4f}")
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)
ax.xaxis.grid(True, which="major", color=GREY, alpha=0.35, lw=0.6)
ax.yaxis.grid(True, color=GREY, alpha=0.25, lw=0.5)
ax.set_ylabel("Price Level", color=WHITE, fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.2f}"))
ax.set_title(
    f"{stock_name} — {FORECAST_DAYS}-Day OLS Forecast  (peaks & troughs)\n"
    f"Pairs: {len(pairs_used)}  ·  Features: {n_avail}  ·  "
    f"Orb: apply={orb_apply}°/sep={orb_sep}°",
    color=GOLD, fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9, facecolor="#1A1A38", labelcolor=WHITE, loc="upper left")
fig2.tight_layout(pad=2.0)
st.image(fig_to_st(fig2), width="stretch")
plt.close(fig2)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 — OLS Full-Period Forecast
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>📉 Chart 3 — OLS Full-Period Forecast</h2>", unsafe_allow_html=True)

fore_ols_cum_c3 = fore_ols_cum_scaled   # scaled full-horizon forecast, same factor as Charts 1 & 2

fig3, ax = plt.subplots(figsize=(20, 7), facecolor=BG)
ax.set_facecolor("#0D0D28")
for sp in ax.spines.values(): sp.set_color(GREY)
ax.tick_params(colors=WHITE, labelsize=8.5)

ax.fill_between(fut_dates, last_actual, fore_ols_cum_c3,
                where=(fore_ols_cum_c3 >= last_actual),
                color="#00AA55", alpha=0.18, zorder=2, label="Cumulative gain")
ax.fill_between(fut_dates, last_actual, fore_ols_cum_c3,
                where=(fore_ols_cum_c3 < last_actual),
                color="#FF3355", alpha=0.18, zorder=2, label="Cumulative loss")
ax.axhline(last_actual, color=GOLD, lw=1.2, ls=":", alpha=0.8, zorder=3,
           label=f"Last actual: {last_actual:,.4f}")
band_c3 = range_band(last_actual, len(fut_dates), sigma_daily)
ax.fill_between(fut_dates, band_c3[0], band_c3[1], color=TEAL, alpha=0.07, zorder=1,
                label="±1 typical move (market volatility)")
ax.plot(fut_dates, fore_ols_cum_c3, color=ORANGE, lw=2.5, zorder=5,
        label=f"OLS forecast (×{ols_vol_scale:,.2f} on {scale_horizon}d moves, cap {max_move_sigma:g})")

peak_yr   = int(np.argmax(fore_ols_cum_c3))
trough_yr = int(np.argmin(fore_ols_cum_c3))
for idx, col, marker, label_s in [
    (peak_yr,   "#FF4466", "^", "Peak"),
    (trough_yr, "#44FF88", "v", "Trough"),
]:
    d = fut_dates[idx]; v = fore_ols_cum_c3[idx]
    ax.scatter([d], [v], color=col, s=100, zorder=9, marker=marker)
    ax.axvline(d, color=col, lw=1.0, ls="--", alpha=0.6, zorder=4)
    va = "bottom" if marker == "^" else "top"
    dy = v * 1.003 if marker == "^" else v * 0.997
    ax.annotate(
        f"  {label_s}\n  {d.strftime('%b %d, %Y')}\n  {v:,.4f}",
        xy=(d, v), xytext=(d, dy),
        color="#FF8899" if marker == "^" else "#88FFAA",
        fontsize=8.5, va=va, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3",
                  facecolor="#1a0010" if marker == "^" else "#001a0a",
                  edgecolor=col, alpha=0.9),
    )

ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8.5)
ax.xaxis.grid(True, which="major", color=GREY, alpha=0.40, lw=0.7)
ax.yaxis.grid(True, color=GREY, alpha=0.25, lw=0.5)
ax.set_ylabel("Price Level (OLS cumulative)", color=WHITE, fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.2f}"))
chg_pct3 = (fore_ols_cum_c3[-1] / last_actual - 1) * 100
ax.set_title(
    f"{stock_name} ({ticker}) — OLS Forecast (scaled for display)  "
    f"{fut_dates[0].strftime('%b %d, %Y')} → {fut_dates[-1].strftime('%b %d, %Y')}\n"
    f"End: {fore_ols_cum_c3[-1]:,.4f}  ({chg_pct3:+.2f}% vs last, chart scale)  ·  Features: {n_avail}",
    color=GOLD, fontsize=11, fontweight="bold",
)
ax.legend(fontsize=9, facecolor="#1A1A38", labelcolor=WHITE, loc="upper left", ncol=2)
fig3.tight_layout(pad=2.0)
st.image(fig_to_st(fig3), width="stretch")
plt.close(fig3)


# ══════════════════════════════════════════════════════════════════════════════
#  PLOT 4 — Logistic Direction Forecast
#
#  Equal-size up/down steps, LOCAL TO THIS PLOT ONLY: fore_log_price_p4 is
#  computed here with a single constant magnitude (mean_abs_ret) for every
#  step, so a predicted "up" day always moves the same amount as a predicted
#  "down" day, regardless of that day's model output scale. This is a
#  plot-local variable -- it does NOT replace the shared `fore_log_price`
#  used by Chart 1's forecast connector/line, which is left untouched.
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>🔮 Chart 4 — Logistic Direction Forecast</h2>", unsafe_allow_html=True)


def get_runs(dates, signals):
    runs = []
    if len(signals) == 0:
        return runs
    cur_sig = signals[0]; cur_start = dates[0]
    for i in range(1, len(signals)):
        if signals[i] != cur_sig:
            runs.append((cur_start, dates[i - 1], cur_sig))
            cur_sig = signals[i]; cur_start = dates[i]
    runs.append((cur_start, dates[-1], cur_sig))
    return runs


runs       = get_runs(fut_dates, y_fore_log)
cum_signal = np.cumsum(y_fore_log)

# Plot-4-only equal-size series: every up step is exactly +mean_abs_ret,
# every down step exactly -mean_abs_ret. Scoped to this plot via its own
# variable name so nothing else on the page is affected.
mean_abs_ret_p4   = np.abs(y_ret).mean()
fore_log_price_p4 = last_actual * np.exp(np.cumsum(y_fore_log * mean_abs_ret_p4))

fig4, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(20, 9), facecolor=BG,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08},
)
for ax in (ax_top, ax_bot):
    ax.set_facecolor("#0D0D28")
    for sp in ax.spines.values(): sp.set_color(GREY)
    ax.tick_params(colors=WHITE, labelsize=8.5)

ax_top.axhline(last_actual, color=GOLD, lw=1.0, ls=":", alpha=0.7)
for start, end, sig in runs:
    col = "#00AA55" if sig == 1 else "#FF3355"
    ax_top.axvspan(start, end + pd.Timedelta(days=1), alpha=0.22, color=col, zorder=1)
ax_top.plot(fut_dates, fore_log_price_p4, color=WHITE, lw=2.2, zorder=5,
            label="Logistic cum. direction (equal-size steps)")
for i in range(1, n_fut):
    if y_fore_log[i] != y_fore_log[i - 1]:
        ax_top.axvline(fut_dates[i], color=GOLD, lw=0.8, ls="--", alpha=0.55, zorder=4)
ax_top.scatter([fut_dates[0]],  [fore_log_price_p4[0]],  color=TEAL,  s=80, zorder=8)
ax_top.scatter([fut_dates[-1]], [fore_log_price_p4[-1]], color=WHITE, s=80, zorder=8)
ax_top.annotate(
    f"{fore_log_price_p4[-1]:,.4f}",
    xy=(fut_dates[-1], fore_log_price_p4[-1]),
    xytext=(8, 4), textcoords="offset points",
    color=WHITE, fontsize=8.5, fontweight="bold",
)
up_patch   = mpatches.Patch(color="#00AA55", alpha=0.5, label="Up period (+1)")
down_patch = mpatches.Patch(color="#FF3355", alpha=0.5, label="Down period (-1)")
ax_top.legend(
    handles=[up_patch, down_patch] + ax_top.get_legend_handles_labels()[0],
    fontsize=8.5, facecolor="#1A1A38", labelcolor=WHITE, loc="upper left", ncol=2,
)
ax_top.set_ylabel("Price-scaled signal", color=WHITE, fontsize=10)
ax_top.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.2f}"))
ax_top.xaxis.set_visible(False)
ax_top.yaxis.grid(True, color=GREY, alpha=0.25, lw=0.5)

ax_bot.axhline(0, color=GOLD, lw=1.0, ls=":", alpha=0.7)
ax_bot.fill_between(fut_dates, 0, cum_signal,
                    where=(cum_signal >= 0), color="#00AA55", alpha=0.45, zorder=2)
ax_bot.fill_between(fut_dates, 0, cum_signal,
                    where=(cum_signal < 0), color="#FF3355", alpha=0.45, zorder=2)
ax_bot.plot(fut_dates, cum_signal, color=WHITE, lw=1.5, zorder=5)
ax_bot.set_ylabel("Cum. signal\n(+1/−1 sum)", color=WHITE, fontsize=9)
ax_bot.yaxis.grid(True, color=GREY, alpha=0.25, lw=0.5)
ax_bot.xaxis.set_major_locator(mdates.MonthLocator())
ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax_bot.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8.5)
ax_bot.xaxis.grid(True, which="major", color=GREY, alpha=0.40, lw=0.7)

fig4.suptitle(
    f"{stock_name} ({ticker}) — Logistic Direction Forecast\n"
    f"{fut_dates[0].strftime('%b %d, %Y')} → {fut_dates[-1].strftime('%b %d, %Y')}  ·  "
    f"Up: {n_up} ({n_up/n_fut*100:.1f}%)  ·  Down: {n_down} ({n_down/n_fut*100:.1f}%)  ·  "
    f"Features: {n_avail}  ·  C=0.1 L2",
    color=GOLD, fontsize=11, fontweight="bold", y=0.998,
)
fig4.tight_layout(pad=2.0)
st.image(fig_to_st(fig4), width="stretch")
plt.close(fig4)


# ══════════════════════════════════════════════════════════════════════════════
#  ACTIVE ASPECTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>🔭 Active Aspects — Last 7 Days + Next 30 Days</h2>", unsafe_allow_html=True)

ols_full_params = pd.Series(np.asarray(ols_full.params),  index=col_names_ols)
ols_full_pvals  = pd.Series(np.asarray(ols_full.pvalues), index=col_names_ols)

with st.spinner("Computing active aspects …"):
    last_date    = dates_all[-1]
    window_start = last_date - pd.Timedelta(days=10)
    window_end   = last_date + pd.Timedelta(days=30)
    past_dates_w = dates_all[dates_all >= window_start]
    fut_dates_w  = pd.date_range(
        start=last_date + pd.Timedelta(days=1), end=window_end, freq=FORECAST_FREQ
    )
    all_win_d = past_dates_w.append(fut_dates_w)

    eph_win  = eph_at(eph, all_win_d)
    avail_w  = [p for p in ALL_PLANETS_ORDERED if p in eph_win.columns]
    pairs_w  = valid_pairs(avail_w, inner_planets)
    all_uw   = sorted(set(p for pr in pairs_w for p in pr))
    lons_w   = {p: eph_win[p].values.astype(float) % 360 for p in all_uw}
    motion_w = {p: np.gradient(np.unwrap(lons_w[p], period=360)) for p in all_uw}

    rows = []
    for pa, pb in pairs_w:
        rel_motion = motion_w[pa] - motion_w[pb]
        for asp in ASPECTS:
            gap     = aspect_gap(lons_w[pa], lons_w[pb], asp)
            abs_gap = np.abs(gap)
            applying   = (((rel_motion > 0) & (gap < 0)) | ((rel_motion < 0) & (gap > 0)))
            separating = ~applying
            base = f"{pa}_T_{pb}__{asp}"
            for col, phase, mask, olim in [
                (f"{base}__apply", "Applying",   applying,   orb_apply),
                (f"{base}__sep",   "Separating", separating, orb_sep),
            ]:
                if col not in ols_full_params.index:
                    continue
                coef = ols_full_params[col]
                for i, date in enumerate(all_win_d):
                    if mask[i] and abs_gap[i] <= olim:
                        rows.append({
                            "Date":      date.date(),
                            "Period":    "PAST" if date <= last_date else "FUTURE",
                            "Planet A":  pa,
                            "Aspect":    ASP_NAMES[asp],
                            "Planet B":  pb,
                            "Phase":     phase,
                            "Orb °":     round(float(abs_gap[i]), 2),
                            "OLS Coef":  round(float(coef), 6),
                            "Effect %":  round(float(coef) * 100, 3),
                            "Direction": "▲ Bullish" if coef > 0 else "▼ Bearish",
                            "p-value":   round(float(ols_full_pvals[col]), 4),
                        })

    asp_table = pd.DataFrame(rows).sort_values(["Date"]).reset_index(drop=True)

if len(asp_table):
    tab1, tab2 = st.tabs(["📅 Last 7 Days", "🔮 Next 30 Days"])
    past_asp = asp_table[asp_table["Period"] == "PAST"].drop(columns=["Period"])
    fut_asp  = asp_table[asp_table["Period"] == "FUTURE"].drop(columns=["Period"])

    def style_aspect_df(df):
        def row_color(row):
            color = "#0a1a0f" if row["Direction"] == "▲ Bullish" else "#1a0a0f"
            dir_c = "#44DD88" if row["Direction"] == "▲ Bullish" else "#FF4466"
            return (["background-color:" + color] * (len(row) - 1)
                    + [f"color:{dir_c};background-color:{color}"])
        return df.style.apply(row_color, axis=1).format({
            "Orb °": "{:.2f}", "OLS Coef": "{:+.6f}",
            "Effect %": "{:+.3f}", "p-value": "{:.4f}",
        })

    with tab1:
        st.markdown(f"**{len(past_asp)} active aspect-days**")
        if len(past_asp):
            st.dataframe(style_aspect_df(past_asp), width="stretch", height=400)
        else:
            st.info("No active aspects in the last 7 trading days.")

    with tab2:
        st.markdown(f"**{len(fut_asp)} active aspect-days**")
        if len(fut_asp):
            st.dataframe(style_aspect_df(fut_asp), width="stretch", height=400)
        else:
            st.info("No active aspects in the next 30 calendar days.")
else:
    st.info("No active aspects found in the window.")


# ══════════════════════════════════════════════════════════════════════════════
#  CURRENT ZODIAC SIGNS / DEGREES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
if use_degree_dummies:
    st.markdown("<h2>♈ Current Planet Degrees (360° Model)</h2>", unsafe_allow_html=True)
else:
    st.markdown("<h2>♈ Current Zodiac Signs</h2>", unsafe_allow_html=True)

eph_today = eph_at(eph, dates_all[-2:]).iloc[[-1]]   # same moment as the model
sign_rows = []
position_col_name = "Degree °" if use_degree_dummies else "Sign"
for planet in sign_planets:
    if planet not in eph_today.columns:
        continue
    lon = float(eph_today[planet].iloc[0]) % 360
    if use_degree_dummies:
        deg_bin      = int(np.floor(lon)) % 360
        col          = f"{planet}_deg_{deg_bin}"
        position_val = deg_bin
    else:
        sign         = SIGNS[int(lon // 30)]
        col          = f"{planet}_sign_{sign}"
        position_val = sign
    coef = float(ols_full_params[col]) if col in ols_full_params.index else float("nan")
    pval = float(ols_full_pvals[col])  if col in ols_full_params.index else float("nan")
    bias = "▲ Bullish" if coef > 0 else "▼ Bearish"
    sign_rows.append({
        "Planet":           planet.capitalize(),
        position_col_name:  position_val,
        "Longitude °":      round(lon, 2),
        "OLS Coef":         round(coef, 6),
        "Effect %":         round(coef * 100, 3),
        "p-value":          round(pval, 4),
        "Bias":             bias,
    })

if sign_rows:
    sign_df = pd.DataFrame(sign_rows)
    def style_sign_df(df):
        def row_color(row):
            color = "#0a1a0f" if row["Bias"] == "▲ Bullish" else "#1a0a0f"
            dir_c = "#44DD88" if row["Bias"] == "▲ Bullish" else "#FF4466"
            return (["background-color:" + color] * (len(row) - 1)
                    + [f"color:{dir_c};background-color:{color}"])
        return df.style.apply(row_color, axis=1).format({
            "Longitude °": "{:.2f}", "OLS Coef": "{:+.6f}",
            "Effect %": "{:+.3f}", "p-value": "{:.4f}",
        })
    st.dataframe(style_sign_df(sign_df), width="stretch")
    st.caption("OLS Coef = this " + ("degree" if use_degree_dummies else "sign")
               + " versus the planet's average " + ("degree" if use_degree_dummies else "sign")
               + " (daily log-return effect). p-value = versus the planet's most frequent "
               + ("degree" if use_degree_dummies else "sign")
               + ", which is the reference of the fit (blank for the reference itself).")
elif sign_planets:
    st.info("No sign/degree-planet data found in ephemeris for the selected planets.")
else:
    st.info("No sign planets selected.")


# ══════════════════════════════════════════════════════════════════════════════
#  LAST 10 DAYS SIGNAL TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>🕐 Last 100 Trading Days — Directional Signal (in-sample)</h2>", unsafe_allow_html=True)

n_total   = len(dates_all)
last100    = list(range(max(0, n_total - 100), n_total))
hist_rows = []
for pos in last100:
    d         = dates_all[pos]
    close_val = float(price_df.loc[d, "Close"])
    prev      = float(price_df.iloc[pos - 1]["Close"]) if pos > 0 else float("nan")
    act_pct   = (close_val - prev) / prev * 100 if (not np.isnan(prev) and prev != 0) else float("nan")
    act_dir   = "▲ UP" if close_val > prev else "▼ DOWN"
    ols_ret   = y_fit_ols_full[pos]
    ols_dir   = "▲ UP" if ols_ret > 0 else "▼ DOWN"
    log_d     = y_fit_log_full[pos]
    log_dir   = "▲ UP" if log_d == 1 else "▼ DOWN"
    hist_rows.append({
        "Date":       str(d.date()),
        "Close":      round(close_val, 4),
        "Actual %":   round(act_pct, 2) if not np.isnan(act_pct) else None,
        "Actual Dir": act_dir,
        "OLS Ret %":  round(ols_ret * 100, 4),
        "OLS Dir":    ols_dir,
        "OLS ✓":      "✓" if ols_dir == act_dir else "✗",
        "Logit Dir":  log_dir,
        "Logit ✓":    "✓" if log_dir == act_dir else "✗",
    })

hist_df = pd.DataFrame(hist_rows)

def style_hist(df):
    def row_style(row):
        styles = []
        bg = "#0d0d28"
        for col in df.columns:
            val = row[col]
            if col in ("OLS ✓", "Logit ✓"):
                c = "#44DD88" if val == "✓" else "#FF4466"
                styles.append(f"color:{c};background-color:{bg};font-weight:700")
            elif col in ("OLS Dir", "Logit Dir", "Actual Dir"):
                c = "#44DD88" if "UP" in str(val) else "#FF4466"
                styles.append(f"color:{c};background-color:{bg}")
            else:
                styles.append(f"background-color:{bg};color:#E8E8F4")
        return styles
    return df.style.apply(row_style, axis=1)

st.dataframe(style_hist(hist_df), width="stretch")

ols_hits = sum(1 for r in hist_rows if r["OLS ✓"] == "✓")
log_hits = sum(1 for r in hist_rows if r["Logit ✓"] == "✓")
n_h      = len(hist_rows)
c1, c2, c3 = st.columns(3)
c1.markdown(metric_html("OLS Hit Rate (last 100d)",   f"{ols_hits}/{n_h}", f"{ols_hits/n_h*100:.0f}% · in-sample"), unsafe_allow_html=True)
c2.markdown(metric_html("Logit Hit Rate (last 100d)", f"{log_hits}/{n_h}", f"{log_hits/n_h*100:.0f}% · in-sample"), unsafe_allow_html=True)
c3.markdown(metric_html(f"OLS Hold-out {_dir_block}d Swings", f"{ols_ho_dir:.0%}",
                        f"{ols_ho_n} unseen blocks · ±{100/np.sqrt(max(ols_ho_n,1)):.0f} pts is noise"),
            unsafe_allow_html=True)
st.caption("In-sample hit rates use the model fitted on ALL data, so they flatter it. The hold-out "
           "score refits on the first 85 % and checks the unseen last 15 %; 50 % = coin toss.")


# ══════════════════════════════════════════════════════════════════════════════
#  DOWNLOAD CSVs
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("<h2>💾 Download Results</h2>", unsafe_allow_html=True)

forecast_df = pd.DataFrame({
    "date":             fut_dates,
    "ols_forecast_ret": y_fore_ols_r,
    "ols_forecast_cum": fore_ols_cum,
    "log_forecast_dir": y_fore_log,
    "log_cum_signal":   fore_log_cum,
    "log_cum_price":    fore_log_price,
})

fitted_df = pd.DataFrame({
    "date":              dates_all,
    "actual_close":      close_all,
    "actual_log_return": y_ret,
    "actual_direction":  y_dir,
    "ols_fitted_return": y_fit_ols_full,
    "ols_cumret_price":  cumret_ols_fit,
    "log_fitted_dir":    y_fit_log_full,
    "log_cumret_price":  cumret_log_fit,
})

col_a, col_b, col_c = st.columns(3)
col_a.download_button(
    "📥 Forecast CSV",
    data=forecast_df.to_csv(index=False).encode(),
    file_name=f"{ticker.replace('=', '_')}_forecast.csv",
    mime="text/csv",
)
col_b.download_button(
    "📥 Fitted Values CSV",
    data=fitted_df.to_csv(index=False).encode(),
    file_name=f"{ticker.replace('=', '_')}_fitted.csv",
    mime="text/csv",
)
if len(asp_table):
    col_c.download_button(
        "📥 Active Aspects CSV",
        data=asp_table.to_csv(index=False).encode(),
        file_name=f"{ticker.replace('=', '_')}_aspects.csv",
        mime="text/csv",
    )

st.markdown(
    f"<hr class='gold'/>"
    f"<p style='text-align:center;color:#555;font-size:11px;letter-spacing:1px'>"
    f"PLANETARY REGRESSION · {stock_name} ({ticker}) · "
    f"OLS R²={ols_is_r2:.4f} · Logit Acc={log_is_acc:.4f} · "
    f"Features={n_avail} · Apply={orb_apply}° Sep={orb_sep}° · "
    f"Retro={len(retro_planets)} · Timing={FEATURE_TIME}</p>",
    unsafe_allow_html=True,
)
