"""Étape 'flaml' : AutoML (FLAML) avec plusieurs budgets de temps, tracé dans MLflow.

Honnêteté du protocole : FLAML choisit ses réglages sur une partie RÉCENTE DU TRAIN (holdout interne
dans le temps). La VALIDATION reste donc intacte et sert à comparer FLAML aux références de la même façon.
Le TEST n'est pas évalué ici.
Usage : python src/train_flaml.py
"""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from flaml import AutoML

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_FEATURE, NUM_FEATURES, dataset

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
flux = pd.read_csv(P["data"]["flux"], parse_dates=["date"])
data = dataset(flux, P["data"]["max_jours_periode_lag"])

# ---------------------------------------------------------------- même découpage que train_baseline.py
dates = sorted(data.date.unique())
nv, nt = P["split"]["val_semaines"], P["split"]["test_semaines"]
if len(dates) < nv + nt + 10:
    sys.exit(f"Trop peu de semaines utilisables ({len(dates)}).")
val_d = dates[-(nt + nv):-nt]
train = data[data.date < val_d[0]].sort_values(["date", CAT_FEATURE])      # trié dans le temps (obligatoire)
val = data[data.date.isin(val_d)]
CATS = sorted(train[CAT_FEATURE].unique())


def X_of(df):
    X = df[NUM_FEATURES].copy()
    for c in CATS:                                   # catégories en 0/1 : l'estimateur extrait reste utilisable seul
        X["cat_" + re.sub(r"\W+", "_", unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode())] = (df[CAT_FEATURE] == c).astype(int)
    return X


def slug(s):
    return re.sub(r"\W+", "_", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()).strip("_")


Xtr, ytr, Xva = X_of(train), train.y.values, X_of(val)


def metrics(df, pred):
    err = (df.y - pred).abs()
    reg = df.y_reguliere.astype(bool)
    m = {"val_mae_pct": float(err.mean()),
         "val_mae_mds_mad": float((err * df.actif_net / 100).mean() / 1e9),
         "val_mae_semaines_regulieres": float(err[reg].mean()) if reg.any() else float("nan")}
    for c, e in err.groupby(df[CAT_FEATURE]):
        m["val_mae_pct__" + slug(c)] = float(e.mean())
    return m


# référence : la médiane par catégorie (la "référence à battre" de l'étape baseline)
ref = metrics(val, val[CAT_FEATURE].map(train.groupby(CAT_FEATURE).y.median()))


def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


dvc_md5 = "inconnu"
if Path("data/raw.dvc").exists():
    m = re.search(r"md5:\s*([0-9a-f]+)", Path("data/raw.dvc").read_text())
    dvc_md5 = m.group(1) if m else "inconnu"
tags = {"etape": "flaml", "git_commit": sh(["git", "rev-parse", "--short", "HEAD"]), "dvc_raw_md5": dvc_md5}

Path("reports").mkdir(exist_ok=True)
mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
results, best_cfgs = {}, {}
with mlflow.start_run(run_name="flaml", tags=tags):
    for budget in P["flaml"]["budgets_secondes"]:
        log_file = Path("reports") / f"flaml_{budget}s.log"
        automl = AutoML()
        automl.fit(X_train=Xtr, y_train=ytr, task="regression", metric="mae", time_budget=budget,
                   seed=P["seed"], eval_method="holdout", split_type="time",
                   split_ratio=P["flaml"]["holdout_ratio"], log_file_name=str(log_file), verbose=0,
                   mlflow_logging=False)   # FLAML ne journalise pas lui-même : on enregistre nous-mêmes ce qui compte
        pred = automl.predict(Xva)
        # contrôle du cours : l'estimateur extrait donne-t-il les mêmes prédictions que l'objet AutoML ?
        try:
            extraction_ok = bool(np.allclose(automl.model.estimator.predict(Xva), pred, atol=1e-6))
        except Exception:
            extraction_ok = False
        m = metrics(val, pred)
        results[str(budget)] = {**m, "best_estimator": automl.best_estimator,
                                "holdout_mae_flaml": float(automl.best_loss)}
        best_cfgs[str(budget)] = {"estimator": automl.best_estimator, "config": automl.best_config}
        with mlflow.start_run(run_name=f"flaml_{budget}s", nested=True, tags={**tags, "modele": "flaml"}):
            mlflow.log_params({"modele": "flaml", "budget_secondes": budget, "seed": P["seed"],
                               "best_estimator": automl.best_estimator,
                               "best_config": json.dumps(automl.best_config),
                               "holdout_ratio": P["flaml"]["holdout_ratio"],
                               "extraction_estimateur_ok": extraction_ok,
                               "n_train": len(train), "n_val": len(val),
                               "features": ",".join(Xtr.columns)})
            mlflow.log_metrics({**m, "holdout_mae_flaml": float(automl.best_loss)})
            if log_file.exists():
                mlflow.log_artifact(str(log_file))

best_b = min(results, key=lambda b: results[b]["val_mae_pct"])
out = {"budgets": results, "meilleur_budget": best_b, "val_mae_pct_flaml": results[best_b]["val_mae_pct"],
       "val_mae_pct_reference_mediane": ref["val_mae_pct"]}
json.dump(out, open("reports/flaml_metrics.json", "w"), indent=2)
json.dump({"budget": best_b, **best_cfgs[best_b]}, open("reports/flaml_best_config.json", "w"), indent=2, default=str)

tab = pd.DataFrame({b: {"modele": r["best_estimator"], "val_mae_pct": r["val_mae_pct"],
                        "val_mae_mds_mad": r["val_mae_mds_mad"]} for b, r in results.items()}).T
tab["écart vs médiane (%)"] = 100 * (tab.val_mae_pct.astype(float) / ref["val_mae_pct"] - 1)
tab.index.name = "budget (s)"
print("\nFLAML sur la validation (plus petit = mieux) :")
print(tab.round(3).to_string())
print(f"\nRéférence médiane : {ref['val_mae_pct']:.3f} | meilleur FLAML : {out['val_mae_pct_flaml']:.3f} (budget {best_b} s)")
print("\nErreur par catégorie (points de %) :")
cats = [k for k in ref if k.startswith("val_mae_pct__")]
print(pd.DataFrame({"médiane": {k[13:]: ref[k] for k in cats},
                    "flaml_meilleur": {k[13:]: results[best_b][k] for k in cats}}).round(3).to_string())