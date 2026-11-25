# Modèles de diffusion pour la prévision probabiliste et l'imputation de séries temporelles

Étude comparative et application aux données financières — projet Machine Learning (équipe de 4, ~40 jours).

## Idée

Réimplémenter **nous-mêmes** un modèle de diffusion (DDPM) pour séries temporelles,
le comparer à des baselines, et l'appliquer à des données financières réelles.
La logique vit dans `src/` ; les notebooks ne font qu'**orchestrer et visualiser**.

## Structure

```
src/
  data/        chargement, masquage, preprocessing
  models/      diffusion (cœur), denoisers (archi), baselines
  training/    boucle d'entraînement + checkpoints/reprise
  evaluation/  métriques (CRPS, RMSE masqué, couverture) + visualisation
  utils.py     seed, device
config/        hyperparamètres (default.yaml)
notebooks/     01_sanity_toy, 02_exchange_rate, 03_comparaison, 04_finance_reel
experiments/   résultats (.csv) + figures
report/        rapport
```

## Convention de forme

Partout : **`(B, L, D)`** — batch, longueur, nb de variables.
`cond_mask` : **1 = observé** (contexte donné au modèle), **0 = à prédire**.

## Démarrage rapide (Colab / Kaggle)

```bash
git clone <url-du-repo>
cd diffusion-ts-finance
pip install -r requirements.txt   # torch/numpy déjà présents sur Colab
```

Puis ouvrir `notebooks/01_sanity_toy.ipynb` et tout exécuter.
Il doit retrouver le résultat validé au J1 (imputation d'une sinusoïde).

## GPU

Un T4 gratuit (Colab) ou Kaggle (30 h/sem/compte) suffit : les données sont légères.
À 4, répartir les expériences entre comptes. **Checkpoints lourds -> Drive partagé**
(ignorés par Git, voir `.gitignore`), **résultats légers (.csv, figures) -> Git**.

## Plan (5 phases)

| Phase | Jours | Objectif |
|---|---|---|
| 0 Fondations | J1–3 | repo propre, modèle toy depuis `src/`, interfaces figées |
| 1 Premier vrai modèle | J4–11 | `exchange_rate` + métriques chiffrées (CRPS, RMSE masqué) |
| 2 Étude comparative | J12–23 | 2ᵉ modèle diffusion + baselines, même protocole |
| 3 Application finance | J24–32 | yfinance (log-returns), prévision + imputation, analyse volatilité |
| 4 Rapport & soutenance | J33–40 | rédaction, reproductibilité, slides, marge |

## Rôles

- **A** — modèles diffusion (`models/diffusion.py`, `models/denoisers.py`)
- **B** — données (`src/data/*`)
- **C** — évaluation & baselines (`evaluation/*`, `models/baselines.py`)
- **D** — entraînement & intégration (`training/*`, `config/`, notebooks)

## État

- [x] Cœur diffusion validé sur tâche jouet (sinusoïdes)
- [ ] Chargement `exchange_rate`
- [ ] Métriques chiffrées branchées
- [ ] Baselines
- [ ] Données financières réelles
- [ ] Rapport
