"""RiskLab — plateforme d'analyse de risque par modèle de diffusion.

Application analytique (prévision probabiliste, VaR / Expected Shortfall, imputation)
destinée à un usage métier. Lancement :  streamlit run app/streamlit_app.py

⚠️ Outil d'aide à la décision — ne constitue pas un conseil financier.
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from app.inference import DiffusionService

MODEL_PATH = os.path.join(ROOT, "app", "artifacts", "model.pt")

# ============================================================== UI THEME
st.set_page_config(page_title="RiskLab", layout="wide", page_icon="📈",
                   initial_sidebar_state="expanded")

PRIMARY, OK, WARN, BAD = "#4f46e5", "#12b76a", "#f79009", "#f04438"
INK, MUTE, LINE, CANVAS = "#101828", "#667085", "#e4e7ec", "#f5f6f8"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
  html, body, [class*="css"] {{ font-family:'Inter',sans-serif; }}
  .stApp {{ background:{CANVAS}; }}
    #MainMenu, footer {{ visibility:hidden; }}
    header[data-testid="stHeader"] {{ background:transparent; }}
  .block-container {{ padding-top:1.2rem; padding-bottom:3rem; max-width:1250px; }}

  .hero {{ background:linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#9333ea 100%);
    border-radius:18px; padding:22px 26px; color:#fff; margin-bottom:18px;
    box-shadow:0 10px 30px rgba(79,70,229,.25); display:flex;
    justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px; }}
  .hero h1 {{ font-size:26px; font-weight:800; margin:0; letter-spacing:-.02em; }}
  .hero p  {{ margin:4px 0 0; opacity:.9; font-size:13.5px; font-weight:500; }}
  .snap {{ background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
    border-radius:14px; padding:12px 18px; text-align:right; backdrop-filter:blur(6px); }}
  .snap .t {{ font-size:12px; opacity:.85; }}
  .snap .p {{ font-size:24px; font-weight:800; line-height:1.1; }}
  .snap .d {{ font-size:13px; font-weight:700; }}

  .verdict {{ border-radius:14px; padding:14px 18px; margin-bottom:16px; font-weight:600;
    display:flex; align-items:center; gap:12px; font-size:14.5px; border:1px solid; }}

  .kpi-row {{ display:flex; gap:14px; margin-bottom:6px; flex-wrap:wrap; }}
  .kpi {{ flex:1; min-width:170px; background:#fff; border:1px solid {LINE};
    border-radius:14px; padding:15px 17px; box-shadow:0 1px 2px rgba(16,24,40,.04); }}
  .kpi .l {{ font-size:12.5px; color:{MUTE}; font-weight:600; margin-bottom:6px;
    text-transform:uppercase; letter-spacing:.03em; }}
  .kpi .v {{ font-size:25px; font-weight:800; color:{INK}; line-height:1.1; }}
  .kpi .s {{ font-size:12.5px; font-weight:600; margin-top:3px; }}

  .stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
  .stTabs [data-baseweb="tab"] {{ height:44px; padding:0 16px; border-radius:10px 10px 0 0;
    font-weight:600; font-size:14px; }}
  .stTabs [aria-selected="true"] {{ background:#fff; color:{PRIMARY}; }}
  .card {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:18px 20px;
    box-shadow:0 1px 2px rgba(16,24,40,.04); margin-bottom:6px; }}
  section[data-testid="stSidebar"] {{ background:#fff; border-right:1px solid {LINE}; }}
  .stButton>button {{ border-radius:10px; font-weight:700; }}
  .foot {{ color:{MUTE}; font-size:12px; text-align:center; margin-top:26px;
    padding-top:14px; border-top:1px solid {LINE}; }}
</style>
""", unsafe_allow_html=True)


def style(fig, title="", h=430):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK, family="Inter")),
        height=h, margin=dict(l=8, r=8, t=46, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#475467", size=12.5),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05, x=1, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="#f0f1f4", zeroline=False, showline=False)
    fig.update_yaxes(gridcolor="#f0f1f4", zeroline=False, showline=False)
    return fig


# ============================================================== RESOURCES
@st.cache_resource
def get_service():
    return DiffusionService(MODEL_PATH)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_prices(ticker, period):
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    s = df["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.dropna()


@st.cache_data(ttl=600, show_spinner=False)
def run_forecast(_svc, ticker, period, n_samples, _rets_hash, rets):
    out = _svc.forecast(np.asarray(rets).reshape(-1, 1), n_samples=n_samples)
    h = _svc.horizon
    return {"fut": out["samples"][:, -h:, 0], "med": out["median"][-h:, 0]}


@st.cache_data(ttl=600, show_spinner=False)
def run_impute(_svc, ticker, period, n_samples, g0, g1, rets):
    L = _svc.window
    mask = np.ones((L, 1), dtype=np.float32)
    mask[g0:g1] = 0.0
    res = _svc.impute(np.asarray(rets).reshape(-1, 1), mask, n_samples=n_samples)
    return {"samples": res["samples"][:, :, 0], "med": res["median"][:, 0]}


try:
    svc = get_service()
except Exception as e:
    st.error(f"Chargement du modèle impossible — {type(e).__name__}: {e}")
    st.stop()

WINDOW, HORIZON, CALIB = svc.window, svc.horizon, svc.calib

# ============================================================== SIDEBAR
sb = st.sidebar
sb.markdown("### 📈 RiskLab")
sb.caption("Analyse de risque par diffusion")
sb.markdown("---")

PRESETS = {
    "Apple — AAPL": "AAPL", "Microsoft — MSFT": "MSFT", "Nvidia — NVDA": "NVDA",
    "Amazon — AMZN": "AMZN", "Alphabet — GOOGL": "GOOGL", "Tesla — TSLA": "TSLA",
    "S&P 500 — SPY": "SPY", "Nasdaq 100 — QQQ": "QQQ", "Or — GLD": "GLD",
    "Bitcoin — BTC-USD": "BTC-USD", "EUR/USD": "EURUSD=X", "Saisie manuelle…": "__c__",
}
sb.markdown("**Actif**")
choice = sb.selectbox("Actif", list(PRESETS), index=0, label_visibility="collapsed")
ticker = (sb.text_input("Ticker Yahoo Finance", "AAPL")
          if PRESETS[choice] == "__c__" else PRESETS[choice])
period = sb.select_slider("Profondeur d'historique",
                          ["6mo", "1y", "2y", "5y", "max"], value="2y")

sb.markdown("---")
sb.markdown("**Position & risque**")
capital = sb.number_input("Capital en position (€)", 0, value=100_000, step=10_000)
levels = sb.multiselect("Seuils VaR / ES (%)", [90, 95, 97.5, 99, 99.5], default=[95, 99])
n_samples = sb.slider("Scénarios simulés", 100, 1000, 300, step=100)
use_calib = sb.toggle("Calibration des intervalles", value=True,
                      help=f"Élargit les intervalles (facteur {CALIB:.1f}) pour viser ~80 % de couverture.")

sb.markdown("---")
sb.caption(f"Horizon **{HORIZON} j ouvrés** · contexte **{WINDOW-HORIZON} j** · "
           f"calibration **×{CALIB:.1f}**")
run = sb.button("🔄  Actualiser l'analyse", type="primary", use_container_width=True)

# ============================================================== DATA + COMPUTE
try:
    with st.spinner("Chargement des données de marché…"):
        ps = fetch_prices(ticker, period)
    prices = ps.to_numpy(dtype=float)
    dates = ps.index
    assert len(prices) > WINDOW + 5
except Exception:
    st.markdown('<div class="hero"><div><h1>📈 RiskLab</h1>'
                '<p>Plateforme d\'analyse de risque par modèle de diffusion</p></div></div>',
                unsafe_allow_html=True)
    st.error(f"Ticker « {ticker} » invalide ou historique insuffisant. Essaie un autre actif.")
    st.stop()

log_ret = np.diff(np.log(prices))
ret_dates = dates[1:]
last_price = float(prices[-1])
day_chg = last_price / float(prices[-2]) - 1

with st.spinner("Simulation du modèle de diffusion…"):
    f = run_forecast(svc, ticker, period, n_samples, len(log_ret), log_ret.tolist())
fut, med_fut = np.asarray(f["fut"]), np.asarray(f["med"])
if not use_calib:
    fut = med_fut[None, :] + (fut - med_fut[None, :]) / CALIB

cum_paths = np.cumsum(fut, axis=1)
price_paths = last_price * np.exp(cum_paths)
med_price = last_price * np.exp(np.cumsum(med_fut))
cum_term = cum_paths[:, -1]
fut_dates = pd.bdate_range(dates[-1], periods=HORIZON + 1)[1:]

exp_ret = float(np.median(cum_term))
vol = float(cum_term.std())
p_loss = float((cum_term < 0).mean())
best, worst = float(np.percentile(cum_term, 95)), float(np.percentile(cum_term, 5))
main_lvl = max(levels) if levels else 95
var_main = -float(np.percentile(cum_term, 100 - main_lvl))
var_main_pct = (1 - np.exp(-var_main)) * 100


def eur(x):
    return f"{x:,.0f}".replace(",", " ")


# ============================================================== HEADER
dcol = OK if day_chg >= 0 else BAD
st.markdown(f"""
<div class="hero">
  <div><h1>📈 RiskLab</h1>
  <p>Prévision probabiliste · VaR &amp; Expected Shortfall · imputation — moteur de diffusion</p></div>
  <div class="snap"><div class="t">{ticker}</div>
    <div class="p">{last_price:,.2f}</div>
    <div class="d" style="color:{'#d1fadf' if day_chg>=0 else '#fecdca'}">
      {day_chg*100:+.2f} % aujourd'hui</div></div>
</div>""".replace(",", " "), unsafe_allow_html=True)

# verdict de risque
if var_main_pct < 5:
    vb, vt, vi = "#ecfdf3", OK, "🟢 Risque modéré"
elif var_main_pct < 12:
    vb, vt, vi = "#fffaeb", WARN, "🟠 Risque élevé"
else:
    vb, vt, vi = "#fef3f2", BAD, "🔴 Risque très élevé"
st.markdown(
    f'<div class="verdict" style="background:{vb};border-color:{vt}33;color:{vt}">'
    f'{vi} — sur {HORIZON} jours, perte potentielle (VaR {main_lvl:g}%) de '
    f'<b>{var_main_pct:.1f}%</b> (~{eur(capital*(1-np.exp(-var_main)))} €) · '
    f'probabilité de perte <b>{p_loss*100:.0f}%</b></div>', unsafe_allow_html=True)

# bandeau KPI
tone_r = "up" if exp_ret >= 0 else "down"
cards = [
    ("Prix actuel", f"{last_price:,.2f}".replace(",", " "), f"{ticker}", "neutral"),
    ("Rendement médian", f"{(np.exp(exp_ret)-1)*100:+.2f} %", f"sur {HORIZON} j ouvrés", tone_r),
    ("Volatilité scénarios", f"{vol*100:.2f} %", "dispersion à l'horizon", "neutral"),
    ("Proba. de perte", f"{p_loss*100:.0f} %", "P(rendement < 0)", "down" if p_loss > .5 else "up"),
    (f"VaR {main_lvl:g}%", f"-{eur(capital*(1-np.exp(-var_main)))} €", f"{var_main_pct:.1f} % du capital", "down"),
]
tc = {"neutral": MUTE, "up": OK, "down": BAD}
html = '<div class="kpi-row">'
for l, v, s, t in cards:
    html += f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div>' \
            f'<div class="s" style="color:{tc[t]}">{s}</div></div>'
st.markdown(html + "</div>", unsafe_allow_html=True)

# ============================================================== TABS
t1, t2, t3, t4, t5 = st.tabs(
    ["🎯 Prévision & risque", "📊 Distribution P&L", "🧪 Scénarios",
     "🩹 Imputation", "📚 Méthodologie"])

# ---------- Prévision & risque ----------
with t1:
    c = st.container()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates[-60:], y=prices[-60:], mode="lines",
                             line=dict(color=INK, width=2), name="Historique"))
    for lo, hi, a in [(5, 95, .10), (10, 90, .14), (25, 75, .20)]:
        yl = np.percentile(price_paths, lo, axis=0)
        yh = np.percentile(price_paths, hi, axis=0)
        fig.add_trace(go.Scatter(x=fut_dates, y=yh, mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut_dates, y=yl, mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=f"rgba(79,70,229,{a})",
                                 name=f"{lo}–{hi} %", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=np.r_[dates[-1:], fut_dates], y=np.r_[last_price, med_price],
                             mode="lines", line=dict(color=PRIMARY, width=2.5, dash="dash"),
                             name="Médiane"))
    st.plotly_chart(style(fig, f"{ticker} — cône de prévision sur {HORIZON} jours ouvrés"),
                    use_container_width=True)

    st.markdown("#### Mesures de risque")
    rows = []
    for lvl in sorted(levels):
        q = np.percentile(cum_term, 100 - lvl)
        var = -q
        tail = cum_term[cum_term <= q]
        es = -tail.mean() if tail.size else var
        rows.append({"Seuil": f"{lvl:g} %",
                     "VaR (%)": f"{(1-np.exp(-var))*100:.2f}",
                     "VaR (€)": eur(capital*(1-np.exp(-var))),
                     "ES / CVaR (%)": f"{(1-np.exp(-es))*100:.2f}",
                     "ES / CVaR (€)": eur(capital*(1-np.exp(-es)))})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("**VaR** : perte maximale attendue au seuil. **ES / CVaR** : perte moyenne "
               "dans la queue au-delà de la VaR — mesure cohérente, plus prudente. "
               + ("Intervalles calibrés." if use_calib else
                  "⚠️ Intervalles **non calibrés** : risque sous-estimé."))

# ---------- Distribution ----------
with t2:
    pnl = (np.exp(cum_term) - 1) * 100
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(x=pnl, nbinsx=55, marker_color="#c7c4f6",
                                marker_line_width=0, name="Scénarios"))
    for lvl in sorted(levels):
        fig2.add_vline(x=np.percentile(pnl, 100 - lvl),
                       line=dict(color=BAD, width=2, dash="dot"),
                       annotation_text=f"VaR {lvl:g}%", annotation_position="top")
    fig2.add_vline(x=0, line=dict(color=MUTE, width=1))
    fig2.update_layout(bargap=.03)
    st.plotly_chart(style(fig2, f"Distribution du P&L sur {HORIZON} jours — {ticker}", 380),
                    use_container_width=True)
    pe = capital * (np.exp(cum_term) - 1)
    a, b, c2, d = st.columns(4)
    a.metric("Meilleur cas (P95)", f"{(np.exp(best)-1)*100:+.2f} %", f"{eur(capital*(np.exp(best)-1))} €")
    b.metric("Pire cas (P5)", f"{(np.exp(worst)-1)*100:+.2f} %", f"{eur(capital*(np.exp(worst)-1))} €")
    c2.metric("Gain moyen", f"{eur(pe[pe>0].mean())} €" if (pe > 0).any() else "—")
    d.metric("Perte moyenne", f"{eur(pe[pe<0].mean())} €" if (pe < 0).any() else "—")

# ---------- Scénarios ----------
with t3:
    fig3 = go.Figure()
    for i in range(min(120, price_paths.shape[0])):
        fig3.add_trace(go.Scatter(x=fut_dates, y=price_paths[i], mode="lines",
                                  line=dict(color="rgba(79,70,229,0.09)", width=1),
                                  showlegend=False, hoverinfo="skip"))
    fig3.add_trace(go.Scatter(x=fut_dates, y=med_price, mode="lines",
                              line=dict(color=PRIMARY, width=3), name="Médiane"))
    st.plotly_chart(style(fig3, f"{ticker} — {min(120,n_samples)} trajectoires simulées"),
                    use_container_width=True)
    df_s = pd.DataFrame(price_paths, columns=[d.strftime("%Y-%m-%d") for d in fut_dates])
    df_s.index.name = "scénario"
    st.download_button("⬇️  Exporter les scénarios (CSV)", df_s.to_csv().encode(),
                       f"scenarios_{ticker}.csv", "text/csv")

# ---------- Imputation ----------
with t4:
    st.caption("Le modèle reconstruit une période manquante à partir du contexte observé.")
    g0d, g1d = WINDOW // 2 - 4, WINDOW // 2 + 4
    gap = st.slider("Période masquée (jours dans la fenêtre)", 5, WINDOW - 5, (g0d, g1d))
    g0, g1 = gap
    seg = log_ret[-WINDOW:]
    sd = ret_dates[-WINDOW:]
    p0 = float(prices[-(WINDOW + 1)])
    with st.spinner("Reconstruction…"):
        r = run_impute(svc, ticker, period, n_samples, g0, g1, seg.tolist())
    samp, medr = np.asarray(r["samples"]), np.asarray(r["med"])
    sp = p0 * np.exp(np.cumsum(samp, axis=1))
    recon = p0 * np.exp(np.cumsum(medr))
    actual = p0 * np.exp(np.cumsum(seg))
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=sd, y=np.percentile(sp, 90, axis=0), mode="lines",
                              line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig4.add_trace(go.Scatter(x=sd, y=np.percentile(sp, 10, axis=0), mode="lines",
                              line=dict(width=0), fill="tonexty",
                              fillcolor="rgba(79,70,229,0.15)", name="10–90 %", hoverinfo="skip"))
    fig4.add_trace(go.Scatter(x=sd, y=actual, mode="lines",
                              line=dict(color=INK, width=2), name="Réel"))
    fig4.add_trace(go.Scatter(x=sd, y=recon, mode="lines",
                              line=dict(color=PRIMARY, width=2, dash="dash"), name="Reconstruction"))
    fig4.add_vrect(x0=sd[g0], x1=sd[g1 - 1], fillcolor=BAD, opacity=.06, line_width=0,
                   annotation_text="masqué", annotation_position="top left")
    st.plotly_chart(style(fig4, f"{ticker} — imputation d'une période masquée"),
                    use_container_width=True)
    m = (np.arange(WINDOW) >= g0) & (np.arange(WINDOW) < g1)
    rmse = float(np.sqrt(np.mean((medr[m] - seg[m]) ** 2)))
    st.metric("RMSE sur la zone masquée (rendements)", f"{rmse:.4f}")

# ---------- Méthodologie ----------
with t5:
    st.markdown(f"""
#### Modèle
Diffusion conditionnelle (type **DDPM**) ré-implémentée et entraînée sur les **log-rendements**
quotidiens. Le débruiteur est un réseau convolutif **dilaté** ; le conditionnement par **masque**
unifie **imputation** (trous internes) et **prévision** (trou terminal).

- Fenêtre de contexte **{WINDOW-HORIZON} jours** · horizon **{HORIZON} jours ouvrés**
- Normalisation par instance (statistiques des points observés) contre la non-stationnarité
- **Calibration ×{CALIB:.1f}** estimée sur la validation pour viser ~80 % de couverture

#### Lecture métier
Sur des actifs efficients, prévoir le **prix** moyen est illusoire (paradoxe de **Meese-Rogoff**).
La valeur de l'outil est la **quantification honnête de l'incertitude** — VaR, Expected Shortfall,
probabilité de perte, scénarios — et la **reconstruction** de séries incomplètes.

#### Limites
- Modèle **univarié** entraîné sur un actif de référence : les autres tickers sont approchés.
- Stationnarité locale supposée ; pas de choc exogène modélisé.

> **Avertissement.** Résultats analytiques et pédagogiques. Ne constituent pas un conseil en investissement.
""")

st.markdown('<div class="foot">RiskLab · moteur de diffusion ré-implémenté · '
            'données Yahoo Finance · outil analytique, pas un conseil financier</div>',
            unsafe_allow_html=True)
