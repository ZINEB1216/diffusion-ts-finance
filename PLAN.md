# Application métier — Quantification du risque & imputation sur séries financières

De la recherche au produit : transformer le modèle de diffusion en un **service déployable**
avec interface, au service d'un analyste financier.

---

## 1. Cadrage métier (honnête)

**Ce que le produit NE fait PAS** : prédire le prix futur / « battre le marché ». Nos résultats
(paradoxe de Meese-Rogoff) montrent que c'est impossible sur des séries efficientes. Promettre cela
serait trompeur.

**Ce que le produit FAIT** (sa vraie valeur) :
1. **Imputation** — reboucher intelligemment les trous dans une série financière (données manquantes,
   jours fériés, capteurs de marché défaillants), avec une incertitude.
2. **Prévision probabiliste de risque** — produire un **cône d'incertitude calibré** sur l'horizon,
   et en déduire des métriques de risque : **VaR** (Value-at-Risk), intervalles de confiance,
   probabilité de dépassement d'un seuil.
3. **Aide à la décision** — visualiser l'incertitude plutôt qu'un chiffre unique trompeur.

**Utilisateur cible** : analyste risque / gestionnaire de portefeuille qui veut *quantifier* l'incertitude,
pas un oracle de prix.

**Disclaimer** (à afficher dans l'UI) : *outil pédagogique/analytique, ne constitue pas un conseil financier.*

---

## 2. Architecture de la solution

```
┌──────────────┐    ┌─────────────────┐    ┌────────────────────┐    ┌──────────────┐
│  yfinance    │──▶ │  Prétraitement  │──▶ │  Service diffusion │──▶ │  Interface   │
│ (données     │    │ (log-returns,   │    │ (impute, forecast, │    │ (Streamlit)  │
│  réelles)    │    │  fenêtrage,     │    │  VaR, calibration) │    │  dashboard   │
│              │    │  normalisation) │    │                    │    │              │
└──────────────┘    └─────────────────┘    └────────────────────┘    └──────────────┘
         ▲                                          ▲
         │                                          │
    (temps réel)                          checkpoint entraîné
                                          (train_yfinance.py)
```

- **Données** : `yfinance` (gratuit) pour les prix réels → log-rendements.
- **Modèle** : le modèle de diffusion déjà développé (dans `src/`), réentraîné sur les données yfinance,
  sauvegardé en checkpoint.
- **Service d'inférence** : `app/inference.py` charge le checkpoint et expose imputation / prévision / risque.
- **Interface** : `app/streamlit_app.py`, un tableau de bord web (saisie du ticker, graphiques, VaR).
- **Déploiement** : Docker → Streamlit Cloud / Hugging Face Spaces / Render (gratuits).

---

## 3. Pile technique

| Couche | Technologie | Pourquoi |
|---|---|---|
| Données | `yfinance`, `pandas`, `numpy` | standard, gratuit |
| Modèle | PyTorch (code `src/` existant) | déjà développé et validé |
| Service | module Python (`inference.py`) | réutilise `src/`, testable |
| Interface | **Streamlit** | rapide à construire pour une app data, rendu pro |
| Déploiement | Docker + Streamlit Cloud / HF Spaces | gratuit, un clic |

> Alternative interface : FastAPI (backend) + React (front) si vous voulez une architecture
> « API + client » plus séparée. Streamlit est recommandé pour aller vite et bien.

---

## 4. Découpage du travail (phases)

**Phase A — Préparer le modèle pour la production**
- [ ] Finaliser `load_yfinance` (déjà esquissé dans `src/data/datasets.py`).
- [ ] `train_yfinance.py` : entraîner le modèle sur les log-rendements d'un/plusieurs tickers,
      estimer le facteur de calibration, **sauvegarder** checkpoint + scaler + facteur dans `app/artifacts/`.

**Phase B — Service d'inférence**
- [ ] `inference.py` : classe `DiffusionService` (charge les artefacts), méthodes `impute`,
      `forecast`, `risk_metrics` (VaR, intervalles), avec calibration appliquée.

**Phase C — Interface**
- [ ] `streamlit_app.py` : saisie ticker + période + horizon ; graphiques (série + imputation + cône) ;
      panneau risque (VaR, couverture) ; disclaimer.

**Phase D — Déploiement**
- [ ] `Dockerfile` + `requirements.txt` ; test local ; déploiement sur Streamlit Cloud / HF Spaces.

**Phase E — Finitions**
- [ ] Gestion d'erreurs (ticker invalide, données manquantes) ; cache des données ;
      tests ; documentation utilisateur.

---

## 5. Principes de conception

- **Honnêteté** : l'UI insiste sur l'incertitude, affiche le disclaimer, ne donne jamais de « signal d'achat ».
- **Réutilisation** : l'app importe `src/` (pas de duplication de code).
- **Reproductibilité** : graines fixées, artefacts versionnés.
- **Déployabilité** : tout tient dans un conteneur Docker, dépendances figées.
