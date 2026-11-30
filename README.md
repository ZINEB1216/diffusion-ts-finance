# Modèles de diffusion pour la prévision probabiliste et l'imputation de séries temporelles

Étude comparative et application aux données financières — **Projet Machine Learning, École Centrale Casablanca**.

Ré-implémentation d'un modèle de diffusion conditionnel (type DDPM, inspiré de **CSDI**) pour l'**imputation**
et la **prévision probabiliste** de séries temporelles, comparé à des références classiques et neuronales, puis
décliné en une **application métier déployable** (*RiskLab*) sur des actifs financiers réels.

> **Conclusion centrale.** Sur la finance efficiente, aucun modèle ne bat la marche aléatoire en précision
> ponctuelle (paradoxe de Meese–Rogoff) ; sur des données structurées (électricité), la diffusion domine
> nettement. La vraie valeur de la diffusion est la **quantification calibrée de l'incertitude**.

---

## Structure du dépôt

```
diffusion-ts-finance/
├── src/                      # moteur réutilisable
│   ├── models/               #   diffusion.py, denoisers.py (conv / transformer / CSDI), baselines.py
│   ├── data/                 #   datasets.py, masking.py, preprocessing.py
│   ├── evaluation/           #   metrics.py (CRPS, RMSE, MAE, couverture), visualize.py
│   ├── training/trainer.py   #   boucle d'entraînement + checkpoints
│   └── utils.py              #   set_seed, device, …
├── notebooks/                # expériences reproductibles (1 → 6)
├── app/                      # application RiskLab (interface + service d'inférence)
│   ├── inference.py          #   DiffusionService : impute / forecast / VaR
│   ├── train_yfinance.py     #   entraîne le modèle sur un actif réel
│   ├── streamlit_app.py      #   tableau de bord
│   └── artifacts/model.pt    #   modèle AAPL pré-entraîné (fourni)
├── config/default.yaml       # hyperparamètres indicatifs
├── Dockerfile                # conteneurisation de l'application
├── PLAN.md                   # cadrage et découpage du travail
├── requirements.txt          # dépendances (versions figées)
└── README.md
```

---

## Installation

Python **3.10 – 3.13** recommandé.

```bash
cd diffusion-ts-finance

python -m venv .venv
# Windows :        .venv\Scripts\activate
# macOS / Linux :  source .venv/bin/activate

pip install -r requirements.txt
```

Les versions sont **figées** dans `requirements.txt` pour garantir la reproductibilité. Sous Linux avec GPU,
`pip` installe automatiquement le build CUDA de PyTorch.

---

## Données

| Jeu | Source | Accès |
|-----|--------|-------|
| `exchange_rate` | 8 taux de change quotidiens (benchmark GluonTS) | téléchargé automatiquement par GluonTS |
| `electricity` | consommation horaire, 10 séries (benchmark GluonTS) | téléchargé automatiquement par GluonTS |
| Actifs réels | Yahoo Finance (actions, indices, crypto, change) | téléchargé à la volée via `yfinance` |

Seul traitement sur les données financières réelles : passage aux **log-rendements**
`r_t = ln(P_t / P_{t-1})`, puis fenêtrage. La normalisation est calée **uniquement sur le train** (anti-fuite).

---

## Reproduire les expériences (notebooks)

Les notebooks sont conçus pour **Google Colab** (clonage du dépôt + installation en première cellule, GPU T4
suffisant). Pour chacun : ouvrir sur Colab, choisir un runtime **GPU**, puis exécuter les cellules de haut en bas.

| Notebook | Contenu |
|----------|---------|
| `1_exploration.ipynb` | analyse exploratoire de `exchange_rate` |
| `2_entrainement.ipynb` | entraînement du modèle de diffusion |
| `3_comparaison.ipynb` | diffusion vs interpolation / marche aléatoire / DeepAR / naïf |
| `4_electricity.ipynb` | jeu structuré (où la diffusion l'emporte) |
| `5_ablation_backbone.ipynb` | ablation d'architecture : conv vs transformer vs CSDI |
| `6_application_yfinance.ipynb` | EDA des données réelles de l'application |

> La graine aléatoire est fixée (`set_seed(42)`). Sur GPU, les résultats peuvent varier au dernier chiffre
> (non-déterminisme CUDA), sans changer les conclusions.

---

## Lancer l'application (RiskLab)

Le modèle pré-entraîné (`app/artifacts/model.pt`, sur AAPL) est fourni : l'application démarre directement.

```bash
streamlit run app/streamlit_app.py
```

Dans l'interface : choisir un actif (AAPL, SPY, BTC-USD, …), puis **Lancer l'analyse**. On obtient un cône de
prévision calibré, les mesures de risque **VaR** et **Expected Shortfall**, les scénarios simulés et un onglet
d'imputation.

**Sur Google Colab (sans installation locale)** — exécuter cette cellule ; elle clone le dépôt, installe les
dépendances et expose l'application par une URL publique temporaire (`trycloudflare.com`) :

```python
import os, time, subprocess
os.chdir('/content')
!rm -rf diffusion-ts-finance
!git clone https://github.com/ZINEB1216/diffusion-ts-finance.git
os.chdir('/content/diffusion-ts-finance')
!pip install -q -r requirements.txt

!wget -q -O /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x /content/cloudflared

env = dict(os.environ, PYTHONPATH="/content/diffusion-ts-finance")
subprocess.Popen(
    ["streamlit", "run", "app/streamlit_app.py", "--server.port", "8501",
     "--server.headless", "true", "--server.enableCORS", "false",
     "--server.enableXsrfProtection", "false"],
    cwd="/content/diffusion-ts-finance", env=env,
    stdout=open("/content/streamlit.log", "w"), stderr=subprocess.STDOUT)
time.sleep(10)

!/content/cloudflared tunnel --url http://localhost:8501
```

La cellule du tunnel **reste en exécution** (c'est normal) ; cliquer sur l'URL `trycloudflare.com` affichée.

**Ré-entraîner sur un autre actif** (optionnel) :

```bash
python -m app.train_yfinance --tickers MSFT --start 2015-01-01 --end 2024-01-01
```

**Déploiement conteneurisé** :

```bash
docker build -t risklab .
docker run -p 8501:8501 risklab
```

---

## Résultats clés

| Tâche | `exchange_rate` (efficient) | `electricity` (structuré) |
|-------|-----------------------------|---------------------------|
| Imputation | interpolation ≳ diffusion | **diffusion** > interpolation |
| Prévision | **marche aléatoire** > diffusion | **diffusion** ≫ marche aléatoire |

L'ablation d'architecture montre une amélioration **monotone** conv → attention temporelle → CSDI
(attention temps + variables), au prix d'un surcoût calculatoire important pour la variante CSDI.

---

## Équipe

**Réalisé par** : Erraji Hamza · Lemouakni Assiya · Makik Zineb · Zennaba Nada
**Encadrant** : Lamrani Youssef

---