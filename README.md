# Prévision des flux hebdomadaires des OPCVM marocains (MLOps)

Projet du module « Déploiement d'applications intelligentes » (EMSI, 5IIR, 2026–2027).
Données : statistiques hebdomadaires des OPCVM publiées par l'AMMC sur data.gov.ma.

**Question** : quelle sera la collecte nette (souscriptions − rachats) de la semaine prochaine pour chaque catégorie
(Actions, Contractuel, Diversifiés, Monétaire, Obligations CT, Obligations MLT), en % de l'actif net ?

## Résultat en bref
| Modèle | Erreur validation | Erreur test |
|---|---|---|
| Naïf (recopier la semaine passée) | 3,464 | 4,663 |
| **Médiane par catégorie (production)** | **2,297** | **2,895** |
| FLAML (xgboost, meilleur de 4 budgets) | 2,255 | 2,794 |

Erreur absolue moyenne, en points de % de l'actif net. FLAML ne bat pas la médiane de façon démontrable
(écart sous la tolérance de 5 %, fixée avant d'ouvrir le test) et perd sur la latence, la taille et l'explicabilité :
**la règle simple reste en production**. Détails, limites et précautions : [MODEL_CARD.md](MODEL_CARD.md).

## Chaîne d'outils
| Besoin | Outil |
|---|---|
| Code | Git / GitHub |
| Données et pipeline reproductibles | DVC (`dvc.yaml`, `dvc.lock`) |
| Suivi des essais, registre, alias `production` / `staging` | MLflow |
| AutoML | FLAML |
| Explicabilité | permutation + SHAP |
| Conteneur | Docker |
| Orchestration hebdomadaire | Prefect |
| Contrôle continu | GitHub Actions + pytest |

## Structure
```
src/            code (ingestion, variables, entraînement, registre, comparaison, explication, API, flux)
tests/          tests pytest (dont l'absence de fuite du futur)
params.yaml     tous les paramètres (aucun nombre magique dans le code)
dvc.yaml        étapes du pipeline : ingest, baseline, flaml, register, compare, explain
reports/        métriques et figures (versionnées avec Git)
Dockerfile      image de l'API de prédiction
MODEL_CARD.md   fiche du modèle retenu
```

## Installation
```powershell
python -m venv .venv ; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
dvc pull                       # récupère les données depuis le stockage DVC
```

## Utilisation
```powershell
python src/download.py 2026    # télécharge les fichiers hebdomadaires manquants
dvc repro                      # exécute tout le pipeline (ingestion -> modèles -> comparaison -> explication)
mlflow ui                      # suivi des essais et registre : http://127.0.0.1:5000
python src/make_model_card.py  # régénère MODEL_CARD.md
pytest -q                      # tests
```

## Déploiement
```powershell
python src/export_model.py                              # exporte le modèle @production
docker build -t opcvm-flux-api:1.0 .
docker run --rm -p 8080:8080 --name opcvm-api opcvm-flux-api:1.0
python src/test_service.py 8080                         # appelle l'API
```
L'image utilise Python 3.10 et les dépendances figées par MLflow (le modèle est sérialisé avec cloudpickle).

## Flux hebdomadaire
```powershell
prefect server start                       # terminal 2
python src/flow_hebdo.py                   # télécharge les nouveaux fichiers puis relance le pipeline
python src/flow_hebdo.py --serve           # planifié : lundi 06:00 (Africa/Casablanca)
```
Seul le téléchargement est réessayé, et seulement en cas de panne réseau. Le flux ne commit rien : un humain relit
les résultats, et le flux signale si l'alias `production` a changé.

## Principes appliqués
- Découpage chronologique (entraînement / validation / test), jamais mélangé.
- Le test n'est ouvert qu'une fois, pour rapporter la performance attendue, jamais pour choisir.
- Aucune information du futur dans les variables (testé dans `tests/test_features.py`).
- Chaque essai MLflow porte le commit Git et l'empreinte des données (`git_commit`, `dvc_raw_md5`).
- Garde-fous : la référence doit battre la baseline naïve, et un challenger doit la battre d'au moins 5 % pour être promu.

## Limites
45 semaines seulement (8 pour le test) : les écarts entre modèles proches ne sont pas démontrables. Les fins de trimestre
et les semaines manquantes sont rares dans les données. Voir [MODEL_CARD.md](MODEL_CARD.md).