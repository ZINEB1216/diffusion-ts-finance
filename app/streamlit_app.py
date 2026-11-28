"""Tableau de bord — Quantification du risque & imputation (modèle de diffusion).

Lancement :  streamlit run app/streamlit_app.py
"""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import yfinance as yf

from app.inference import DiffusionService

st.set_page_config(page_title="Risque & diffusion", layout="wide")
st.title("📈 Quantification du risque sur séries financières")
st.caption("Outil analytique fondé sur un modèle de diffusion probabiliste. "
           "⚠️ Pédagogique — ne constitue pas un conseil financier.")


@st.cache_resource
def get_service():
    return DiffusionService("app/artifacts/model.pt")


try:
    svc = get_service()
except Exception as e:
    st.error("Modèle introuvable. Lance d'abord : `python -m app.train_yfinance --tickers AAPL`")
    st.stop()

# ----- Entrées -----
col = st.sidebar
col.header("Paramètres")
ticker = col.text_input("Ticker", "AAPL")
period = col.selectbox("Historique", ["6mo", "1y", "2y", "5y"], index=1)
n_samples = col.slider("Nb d'échantillons", 50, 500, 200, step=50)
go = col.button("Analyser")

if go:
    # ----- Données réelles -----
    try:
        df = yf.download(ticker, period=period, progress=False)["Close"].dropna()
        prices = df.to_numpy().reshape(-1, 1)
        assert len(prices) > svc.window + 2
    except Exception:
        st.error("Ticker invalide ou données insuffisantes.")
        st.stop()

    log_returns = np.diff(np.log(prices), axis=0)            # (T-1, 1)

    # ----- Prévision probabiliste -----
    out = svc.forecast(log_returns[-(svc.window):], n_samples=n_samples)
    h = svc.horizon
    med_r = out["median"][-h:, 0]
    q10_r, q90_r = out["q10"][-h:, 0], out["q90"][-h:, 0]

    # reconstruction des prix à partir des rendements prévus
    last_price = float(prices[-1, 0])
    med_price = last_price * np.exp(np.cumsum(med_r))
    q10_price = last_price * np.exp(np.cumsum(q10_r))
    q90_price = last_price * np.exp(np.cumsum(q90_r))

    # ----- Affichage -----
    c1, c2 = st.columns([3, 1])
    with c1:
        fig, ax = plt.subplots(figsize=(10, 4))
        hist = prices[-60:, 0]
        ax.plot(range(len(hist)), hist, "k-", label="Historique")
        xf = range(len(hist) - 1, len(hist) - 1 + h)
        ax.plot(xf, med_price, "b--", label="Prévision (médiane)")
        ax.fill_between(xf, q10_price, q90_price, color="blue", alpha=0.2,
                        label="Intervalle 10–90 % (calibré)")
        ax.set_title(f"{ticker} — prévision probabiliste sur {h} jours")
        ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig)
    with c2:
        st.subheader("Risque")
        st.metric("VaR 95 % (horizon)", f"{out['VaR_95'][0]*100:.2f} %")
        st.metric("VaR 99 % (horizon)", f"{out['VaR_99'][0]*100:.2f} %")
        st.caption("Perte maximale attendue sur l'horizon, au seuil de confiance indiqué.")

    st.info("Lecture : le **cône** s'élargit avec l'horizon — c'est l'incertitude, pas une "
            "prédiction certaine. Sur des actifs efficients, la valeur de l'outil est cette "
            "quantification du risque, non la prévision du prix.")
else:
    st.write("👈 Saisis un ticker et clique sur **Analyser**.")
