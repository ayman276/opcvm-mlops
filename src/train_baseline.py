import json
import re
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_FEATURE, FEATURES, NUM_FEATURES, dataset

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
flux = pd.read_csv(P["data"]["flux"], parse_dates=["date"])
data = dataset(flux, P["data"]["max_jours_periode_lag"])

# ---------------------------------------------------------------- découpage par dates
dates = sorted(data.date.unique())
nv, nt = P["split"]["val_semaines"], P["split"]["test_semaines"]
if len(dates) < nv + nt + 10:
    sys.exit(f"Trop peu de semaines utilisables ({len(dates)}) pour {nv}+{nt} semaines de val/test.")
test_d, val_d = dates[-nt:], dates[-(nt + nv):-nt]
train = data[data.date < val_d[0]]
val = data[data.date.isin(val_d)]
print(f"semaines utilisables : {len(dates)} | train {train.date.nunique()} ({len(train)} lignes), "
      f"val {len(val_d)} ({len(val)} lignes), test {len(test_d)} (non évalué)")


# ---------------------------------------------------------------- métriques
def metrics(df, pred):
    err = (df.y - pred).abs()
    reg = df.y_reguliere.astype(bool)
    return {"val_mae_pct": float(err.mean()),                                    # en points de %
            "val_mae_mds_mad": float((err * df.actif_net / 100).mean() / 1e9),  # en milliards de MAD
            "val_mae_semaines_regulieres": float(err[reg].mean()) if reg.any() else float("nan")}


# ---------------------------------------------------------------- les trois références
med = train.groupby(CAT_FEATURE).y.median()
ridge = make_pipeline(
    ColumnTransformer([("num", StandardScaler(), NUM_FEATURES),
                       ("cat", OneHotEncoder(handle_unknown="ignore"), [CAT_FEATURE])]),
    Ridge(alpha=1.0, random_state=P["seed"]))
ridge.fit(train[FEATURES], train.y)

models = {
    "naive": ("même valeur que la semaine précédente", val["cible_t"]),
    "mediane": ("médiane de la catégorie (train)", val[CAT_FEATURE].map(med)),
    "ridge": ("régression linéaire Ridge", pd.Series(ridge.predict(val[FEATURES]), index=val.index)),
}


# ---------------------------------------------------------------- traçabilité (chaîne d'audit)
def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


dvc_md5 = "inconnu"
if Path("data/raw.dvc").exists():
    m = re.search(r"md5:\s*([0-9a-f]+)", Path("data/raw.dvc").read_text())
    dvc_md5 = m.group(1) if m else "inconnu"
tags = {"etape": "baseline", "git_commit": sh(["git", "rev-parse", "--short", "HEAD"]), "dvc_raw_md5": dvc_md5}

mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
results = {}
with mlflow.start_run(run_name="baselines", tags=tags):
    for name, (desc, pred) in models.items():
        with mlflow.start_run(run_name=name, nested=True, tags={**tags, "modele": name}):
            mlflow.log_params({"modele": name, "description": desc, "features": ",".join(FEATURES),
                               "n_train": len(train), "n_val": len(val), "seed": P["seed"],
                               "train_fin": str(pd.Timestamp(train.date.max()).date()),
                               "val_debut": str(pd.Timestamp(val_d[0]).date()),
                               "val_fin": str(pd.Timestamp(val_d[-1]).date()),
                               "max_jours_periode_lag": P["data"]["max_jours_periode_lag"]})
            m = metrics(val, pred)
            mlflow.log_metrics(m)
            results[name] = m

best = min(results, key=lambda k: results[k]["val_mae_pct"])
results["reference_a_battre"] = {"modele": best, "val_mae_pct": results[best]["val_mae_pct"]}
Path("reports").mkdir(exist_ok=True)
json.dump(results, open("reports/baseline_metrics.json", "w"), indent=2)

print(f"\nMAE sur la validation (plus petit = mieux) :")
print(pd.DataFrame({k: v for k, v in results.items() if k != "reference_a_battre"}).T.round(3).to_string())
print(f"\nRéférence à battre : « {best} » (MAE {results[best]['val_mae_pct']:.3f} points de %)")