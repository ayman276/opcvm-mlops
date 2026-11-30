"""Étape 'register' : trois candidats -> garde-fou de qualité -> registre MLflow -> alias 'production'.

Candidats (tous enregistrés comme versions d'UN MÊME modèle du registre) :
  mediane : règle simple, médiane de la catégorie
  ridge   : régression linéaire
  flaml   : meilleure configuration FLAML (reports/flaml_best_config.json), ré-entraînée à l'identique

Garde-fous :
  1. la référence (médiane) doit battre la baseline naïve, sinon on ARRÊTE (erreur) ;
  2. un challenger ne prend l'alias 'production' que s'il bat la référence d'au moins gate.min_amelioration_pct.
Le TEST n'est pas évalué ici. Usage : python src/register_models.py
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
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_FEATURE, NUM_FEATURES, dataset

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
NAME = P["registry"]["nom_modele"]
SEUIL = P["gate"]["min_amelioration_pct"]
flux = pd.read_csv(P["data"]["flux"], parse_dates=["date"])
data = dataset(flux, P["data"]["max_jours_periode_lag"])

# ---------------------------------------------------------------- même découpage que les étapes précédentes
dates = sorted(data.date.unique())
nv, nt = P["split"]["val_semaines"], P["split"]["test_semaines"]
if len(dates) < nv + nt + 10:
    sys.exit(f"Trop peu de semaines utilisables ({len(dates)}).")
val_d = dates[-(nt + nv):-nt]
train = data[data.date < val_d[0]].sort_values(["date", CAT_FEATURE])
val = data[data.date.isin(val_d)]
CATS = sorted(train[CAT_FEATURE].unique())


def slug(s):
    return re.sub(r"\W+", "_", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()).strip("_")


def X_of(df):
    X = df[NUM_FEATURES].copy()
    for c in CATS:
        X["cat_" + slug(c)] = (df[CAT_FEATURE] == c).astype(int)
    return X


Xtr, ytr, Xva = X_of(train), train.y.values, X_of(val)


def mae_pct(df, pred):
    return float((df.y - pred).abs().mean())


def metrics(df, pred):
    err = (df.y - pred).abs()
    reg = df.y_reguliere.astype(bool)
    m = {"val_mae_pct": float(err.mean()),
         "val_mae_mds_mad": float((err * df.actif_net / 100).mean() / 1e9),
         "val_mae_semaines_regulieres": float(err[reg].mean()) if reg.any() else float("nan")}
    for c, e in err.groupby(df[CAT_FEATURE]):
        m["val_mae_pct__" + slug(c)] = float(e.mean())
    return m


# ---------------------------------------------------------------- les candidats
class MedianeParCategorie(BaseEstimator, RegressorMixin):
    """Règle simple : prédit la médiane (apprise sur le train) de la catégorie de la ligne."""

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.cols_ = [c for c in X.columns if c.startswith("cat_")]
        self.med_ = np.array([np.median(y[X[c].to_numpy() == 1]) for c in self.cols_])
        return self

    def predict(self, X):
        return X[self.cols_].to_numpy() @ self.med_


mediane = MedianeParCategorie().fit(Xtr, ytr)
ridge = make_pipeline(ColumnTransformer([("num", StandardScaler(), NUM_FEATURES)], remainder="passthrough"),
                      Ridge(alpha=1.0, random_state=P["seed"])).fit(Xtr, ytr)

cfg_path = Path("reports/flaml_best_config.json")
if not cfg_path.exists():
    sys.exit("reports/flaml_best_config.json introuvable : lance d'abord python src/train_flaml.py")
cfg = json.load(open(cfg_path))
automl = AutoML()                 # ré-entraîne EXACTEMENT la meilleure configuration (une seule itération)
automl.fit(X_train=Xtr, y_train=ytr, task="regression", metric="mae", estimator_list=[cfg["estimator"]],
           starting_points={cfg["estimator"]: cfg["config"]}, max_iter=1, seed=P["seed"],
           eval_method="holdout", split_type="time", split_ratio=P["flaml"]["holdout_ratio"],
           verbose=0, mlflow_logging=False)
flaml_model = automl.model.estimator

candidats = {"mediane": mediane, "ridge": ridge, "flaml": flaml_model}
preds = {k: np.asarray(m.predict(Xva), float) for k, m in candidats.items()}
res = {k: metrics(val, p) for k, p in preds.items()}
naive_mae = mae_pct(val, val["cible_t"])

# ---------------------------------------------------------------- garde-fou 1 : la référence doit battre la naïve
ref_mae = res["mediane"]["val_mae_pct"]
print(f"baseline naïve : {naive_mae:.3f} | référence médiane : {ref_mae:.3f}")
if ref_mae >= naive_mae:
    sys.exit("GARDE-FOU : la référence ne bat pas la baseline naïve. Arrêt, rien n'est promu.")


# ---------------------------------------------------------------- traçabilité
def sh(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "inconnu"


dvc_md5 = "inconnu"
if Path("data/raw.dvc").exists():
    m = re.search(r"md5:\s*([0-9a-f]+)", Path("data/raw.dvc").read_text())
    dvc_md5 = m.group(1) if m else "inconnu"
tags = {"etape": "register", "git_commit": sh(["git", "rev-parse", "--short", "HEAD"]), "dvc_raw_md5": dvc_md5}

mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
client = MlflowClient()
versions = {}
with mlflow.start_run(run_name="registre", tags=tags):
    for nom, model in candidats.items():
        with mlflow.start_run(run_name=f"candidat_{nom}", nested=True, tags={**tags, "modele": nom}):
            mlflow.log_params({"modele": nom, "seed": P["seed"], "n_train": len(train), "n_val": len(val),
                               "features": ",".join(Xtr.columns)})
            if nom == "flaml":
                mlflow.log_params({"flaml_estimateur": cfg["estimator"], "flaml_config": json.dumps(cfg["config"])})
            mlflow.log_metrics(res[nom])
            info = mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME,
                                            signature=infer_signature(Xtr, model.predict(Xtr)),
                                            input_example=Xtr.head(3), serialization_format="cloudpickle")
            versions[nom] = str(info.registered_model_version)

# ---------------------------------------------------------------- garde-fou 2 : qui prend l'alias production ?
decision = {}
for nom in ("ridge", "flaml"):
    amel = 100 * (ref_mae - res[nom]["val_mae_pct"]) / ref_mae
    decision[nom] = {"val_mae_pct": res[nom]["val_mae_pct"], "amelioration_vs_mediane_pct": amel,
                     "passe_le_garde_fou": bool(amel >= SEUIL)}
passent = [n for n, d in decision.items() if d["passe_le_garde_fou"]]
gagnant = min(passent, key=lambda n: res[n]["val_mae_pct"]) if passent else "mediane"
autres = [n for n in candidats if n != gagnant]
challenger = min(autres, key=lambda n: res[n]["val_mae_pct"])
client.set_registered_model_alias(NAME, "production", versions[gagnant])
client.set_registered_model_alias(NAME, "staging", versions[challenger])
for nom, v in versions.items():
    client.set_model_version_tag(NAME, v, "candidat", nom)
    client.set_model_version_tag(NAME, v, "val_mae_pct", f"{res[nom]['val_mae_pct']:.4f}")
    client.set_model_version_tag(NAME, v, "decision", "production" if nom == gagnant else
                                 ("staging" if nom == challenger else "non retenu"))

# ---------------------------------------------------------------- contrôle : recharger PAR ALIAS (jamais par numéro de version)
rechargé = mlflow.pyfunc.load_model(f"models:/{NAME}@production")
ok = bool(np.allclose(np.asarray(rechargé.predict(Xva), float), preds[gagnant], atol=1e-6))
if not ok:
    sys.exit("Le modèle rechargé par alias ne redonne pas les mêmes prédictions.")

out = {"seuil_amelioration_pct": SEUIL, "baseline_naive_val_mae_pct": naive_mae,
       "reference_mediane_val_mae_pct": ref_mae, "candidats": decision,
       "production": {"modele": gagnant, "version": int(versions[gagnant]), "val_mae_pct": res[gagnant]["val_mae_pct"]},
       "staging": {"modele": challenger, "version": int(versions[challenger])},
       "rechargement_par_alias_ok": ok}
Path("reports").mkdir(exist_ok=True)
json.dump(out, open("reports/registry_decision.json", "w"), indent=2)

print(f"\nSeuil du garde-fou : le challenger doit faire au moins {SEUIL} % mieux que la médiane\n")
print(pd.DataFrame({n: {"val_mae_pct": round(res[n]["val_mae_pct"], 3), "version": versions[n],
                        "amélioration vs médiane (%)": round(100 * (ref_mae - res[n]["val_mae_pct"]) / ref_mae, 1),
                        "alias": "production" if n == gagnant else ("staging" if n == challenger else "-")}
                    for n in candidats}).T.to_string())
print(f"\nPRODUCTION -> « {gagnant} » (version {versions[gagnant]}) ; rechargement par alias : {'OK' if ok else 'ÉCHEC'}")