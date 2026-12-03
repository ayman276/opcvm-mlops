"""Génère MODEL_CARD.md à partir des rapports (aucun chiffre écrit à la main) et l'archive dans MLflow.
Prérequis : register_models.py, compare_models.py et explain.py ont tourné. Usage : python src/make_model_card.py
"""
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_FEATURE
from prep import prepare

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
NAME = P["registry"]["nom_modele"]
mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
R = lambda f: json.load(open(f"reports/{f}", encoding="utf-8"))
reg, cmp_, exp = R("registry_decision.json"), R("comparison.json"), R("explain.json")
flux = pd.read_csv(P["data"]["flux"], parse_dates=["date"])
train, val, test, X_of = prepare(P)


def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


prod, stg = cmp_["production"], cmp_["staging"]
model = mlflow.sklearn.load_model(f"models:/{NAME}@production")
err = (test.y - np.asarray(model.predict(X_of(test)), float)).abs()
par_cat = err.groupby(test[CAT_FEATURE]).mean()
naive_cat = (test.y - test["cible_t"]).abs().groupby(test[CAT_FEATURE]).mean()
dvc_md5 = "inconnu"
if Path("data/raw.dvc").exists():
    m = re.search(r"md5:\s*([0-9a-f]+)", Path("data/raw.dvc").read_text())
    dvc_md5 = m.group(1) if m else "inconnu"
perm = exp["production"]["permutation"]
perm_txt = ", ".join(f"{k} ({v['hausse_mae_moy']:+.3f})" for k, v in
                     sorted(perm.items(), key=lambda kv: -kv[1]["hausse_mae_moy"])[:3])
d = lambda s: pd.Timestamp(s).date()
gain = 100 * (cmp_["reference_naive_test_mae_pct"] - prod["test_mae_pct"]) / cmp_["reference_naive_test_mae_pct"]
gain_txt = (f"sur le test, le modèle retenu réduit l'erreur de {gain:.0f} % par rapport à la baseline naïve" if gain > 0 else
            "sur le test, le modèle retenu ne fait PAS mieux que la baseline naïve") + \
           "; avec si peu de semaines, un écart faible entre deux modèles n'est pas démontré."

md = f"""# Model Card — {NAME}

## Résumé
- **Modèle retenu (alias `production`)** : `{prod['modele']}` — version {prod['version']} du registre MLflow.
- **Tâche** : prédire, pour chaque catégorie d'OPCVM, la collecte nette de la semaine suivante (souscriptions − rachats),
  exprimée en **% de l'actif net de la période précédente**.
- **Décision de la comparaison** : {cmp_['verdict']} — {cmp_['raison']}.

## Usage prévu et hors usage
- Prévoir l'ordre de grandeur des flux hebdomadaires par catégorie pour du suivi et de la planification.
- **Hors usage** : conseil en investissement, décision d'achat ou de vente de parts, prévision sur une catégorie absente des données.

## Données
- Source : statistiques hebdomadaires OPCVM de l'AMMC, publiées sur data.gov.ma (version des données : empreinte DVC `{dvc_md5}`).
- {flux.date.nunique()} fichiers hebdomadaires, du {d(flux.date.min())} au {d(flux.date.max())}, {flux[CAT_FEATURE].nunique()} catégories, {len(flux)} lignes.
- Variables connues à la date de prédiction uniquement (collecte récente, performance de l'indice, part de marché, calendrier de la semaine à prédire).

## Découpage (chronologique, sans mélange)
| Jeu | Semaines | Période |
|---|---|---|
| Entraînement | {train.date.nunique()} | {d(train.date.min())} → {d(train.date.max())} |
| Validation (choix du modèle) | {val.date.nunique()} | {d(val.date.min())} → {d(val.date.max())} |
| Test (rapporté une seule fois, ne sert pas à choisir) | {test.date.nunique()} | {d(test.date.min())} → {d(test.date.max())} |

## Performances (erreur absolue moyenne, en points de % de l'actif net ; plus petit = mieux)
| | Naïf | Production ({prod['modele']}) | Staging ({stg['modele']}) |
|---|---|---|---|
| Validation | {reg['baseline_naive_val_mae_pct']:.3f} | {reg['production']['val_mae_pct']:.3f} | — |
| **Test** | {cmp_['reference_naive_test_mae_pct']:.3f} | **{prod['test_mae_pct']:.3f}** | {stg['test_mae_pct']:.3f} |

En milliards de MAD, l'erreur moyenne sur le test est de {prod['test_mae_mds_mad']:.2f} Mds par catégorie et par semaine.

Erreur sur le test par catégorie (production, points de %) :

| Catégorie | Production | Naïf |
|---|---|---|
""" + "\n".join(f"| {c} | {par_cat[c]:.3f} | {naive_cat[c]:.3f} |" for c in par_cat.index) + f"""

## Comparaison sur quatre axes (production contre staging)
| Axe | Production | Staging | Vainqueur |
|---|---|---|---|
| Score (test) | {prod['test_mae_pct']:.3f} | {stg['test_mae_pct']:.3f} | {cmp_['vainqueurs']['score']} |
| Latence p95 (ms) | {prod['latence_p95_ms']:.2f} | {stg['latence_p95_ms']:.2f} | {cmp_['vainqueurs']['latence']} |
| Taille (Ko) | {prod['taille_ko']:.1f} | {stg['taille_ko']:.1f} | {cmp_['vainqueurs']['taille']} |
| Explicabilité (1 = lisible) | {prod['explicabilite_rang']} | {stg['explicabilite_rang']} | {cmp_['vainqueurs']['explicabilite']} |

Règle fixée avant de regarder le test : le challenger remplace la production s'il gagne sur le score au-delà de la tolérance
({P['comparaison']['tolerance_score_pct']} %) et perd sur au plus un autre axe.

## Ce que regarde le modèle (importance par permutation, validation)
Hausse de l'erreur quand la variable est mélangée : {perm_txt}. Les valeurs détaillées et les figures SHAP du challenger sont dans
`reports/explain.json` et `reports/figures/`.

## Limites et risques connus
- **Peu d'historique** : {flux.date.nunique()} semaines seulement, dont {test.date.nunique()} pour le test. L'incertitude sur les chiffres ci-dessus est importante.
- **Fins de trimestre** : les volumes de souscriptions et de rachats y sont nettement plus élevés ; ces semaines sont rares dans les données.
- **Semaines irrégulières** : jours fériés (fichiers décalés) et au moins une semaine absente ; les variables passées ne sont utilisées
  que si l'écart entre deux fichiers reste raisonnable (`max_jours_periode_lag` = {P['data']['max_jours_periode_lag']} jours).
- **Dérive** : un changement de régime du marché ou de la publication AMMC dégraderait le modèle sans prévenir ; suivre l'erreur réelle chaque semaine.
- **Gain à relativiser** : {gain_txt}

## Précautions techniques
- Modèle sérialisé avec `cloudpickle` : le recharger avec des versions compatibles (ici Python {platform.python_version()}, scikit-learn {sklearn.__version__}, MLflow {mlflow.__version__}).
- Chargement toujours par alias : `models:/{NAME}@production` (jamais par numéro de version).
- Traçabilité : commit Git `{sh(['git', 'rev-parse', '--short', 'HEAD'])}`, graine {P['seed']}, paramètres dans `params.yaml`.
"""
Path("MODEL_CARD.md").write_text(md, encoding="utf-8")
with mlflow.start_run(run_name="model_card", tags={"etape": "model_card", "git_commit": sh(["git", "rev-parse", "--short", "HEAD"]), "dvc_raw_md5": dvc_md5}):
    mlflow.log_artifact("MODEL_CARD.md")
print("MODEL_CARD.md écrit et archivé dans MLflow.\n")
print(md[:1800])