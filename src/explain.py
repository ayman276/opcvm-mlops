"""Étape 'explain' : que regardent les deux finalistes ? (importance par permutation + SHAP), sur la VALIDATION.

- Importance par permutation : on mélange une variable (la catégorie est mélangée d'un bloc) et on mesure
  de combien l'erreur MAE augmente. Plus l'erreur monte, plus le modèle s'appuie sur cette variable.
- SHAP (seulement pour un modèle à arbres) : contribution de chaque variable à chaque prédiction.
Le TEST n'est pas utilisé ici. Usage : python src/explain.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
import yaml
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).parent))
from features import NUM_FEATURES
from prep import prepare

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
E = P["explication"]
NAME = P["registry"]["nom_modele"]
mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
client = MlflowClient()
FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

train, val, test, X_of = prepare(P)
Xva, yva = X_of(val), val.y.to_numpy()
cat_cols = [c for c in Xva.columns if c.startswith("cat_")]
groupes = {**{f: [f] for f in NUM_FEATURES}, "categorie": cat_cols}      # la catégorie = un seul bloc


def mae(model, X):
    return float(np.abs(yva - np.asarray(model.predict(X), float)).mean())


def permutation(model, n, seed):
    rng = np.random.default_rng(seed)
    base = mae(model, Xva)
    res = {}
    for nom, cols in groupes.items():
        hausses = []
        for _ in range(n):
            Xp = Xva.copy()
            Xp[cols] = Xva[cols].to_numpy()[rng.permutation(len(Xva))]
            hausses.append(mae(model, Xp) - base)
        res[nom] = {"hausse_mae_moy": float(np.mean(hausses)), "hausse_mae_std": float(np.std(hausses))}
    return base, res


def shap_groupe(model):
    """SHAP moyen en valeur absolue par variable (les colonnes de catégorie sont regroupées). None si non applicable."""
    Xs = Xva.sample(min(len(Xva), E["max_lignes_shap"]), random_state=P["seed"])
    try:
        sv = np.asarray(shap.TreeExplainer(model).shap_values(Xs))
    except Exception:
        return None, None, None
    cols = list(Xs.columns)
    g = {f: np.abs(sv[:, cols.index(f)]).mean() for f in NUM_FEATURES}
    g["categorie"] = np.abs(sv[:, [cols.index(c) for c in cat_cols]].sum(axis=1)).mean()
    return {k: float(v) for k, v in g.items()}, sv, Xs


roles = {}
for alias in ("production", "staging"):
    mv = client.get_model_version_by_alias(NAME, alias)
    roles[alias] = {"modele": mv.tags.get("candidat", "?"), "version": int(mv.version),
                    "obj": mlflow.sklearn.load_model(f"models:/{NAME}@{alias}")}

sortie = {"base": "validation", "n_lignes": int(len(Xva))}
for alias, r in roles.items():
    base, perm = permutation(r["obj"], E["n_repeats"], P["seed"])
    shp, sv, Xs = shap_groupe(r["obj"])
    sortie[alias] = {"modele": r["modele"], "version": r["version"], "val_mae_pct": base,
                     "permutation": perm, "shap_moyen_abs": shp}
    # --- figure : importance par permutation
    ordre = sorted(perm, key=lambda k: perm[k]["hausse_mae_moy"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(ordre, [perm[k]["hausse_mae_moy"] for k in ordre], xerr=[perm[k]["hausse_mae_std"] for k in ordre], color="#4C78A8")
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_xlabel("Hausse de l'erreur MAE si la variable est mélangée (points de %)")
    ax.set_title(f"{alias} : {r['modele']} (v{r['version']}) — permutation, validation")
    fig.tight_layout()
    fig.savefig(FIG / f"permutation_{alias}.png", dpi=130)
    plt.close(fig)
    # --- figure : SHAP (modèles à arbres uniquement)
    if sv is not None:
        plt.figure()
        shap.summary_plot(sv, Xs, show=False, max_display=15)
        plt.title(f"SHAP — {r['modele']} (v{r['version']}), validation")
        plt.tight_layout()
        plt.savefig(FIG / f"shap_{alias}.png", dpi=130)
        plt.close()

json.dump(sortie, open("reports/explain.json", "w"), indent=2, ensure_ascii=False)

with mlflow.start_run(run_name="explication", tags={"etape": "explication"}):
    mlflow.log_params({"n_repeats": E["n_repeats"], "base": "validation"})
    for alias in roles:
        for f, v in sortie[alias]["permutation"].items():
            mlflow.log_metric(f"perm__{alias}__{f}", v["hausse_mae_moy"])
    mlflow.log_artifact("reports/explain.json")
    mlflow.log_artifacts(str(FIG), artifact_path="figures")

# ---------------------------------------------------------------- affichage
print(f"Base : validation ({len(Xva)} lignes). Hausse d'erreur (points de %) quand la variable est mélangée :\n")
tab = pd.DataFrame({f"{a} ({sortie[a]['modele']})": {k: v["hausse_mae_moy"] for k, v in sortie[a]["permutation"].items()}
                    for a in roles}).sort_values(f"production ({sortie['production']['modele']})", ascending=False)
print(tab.round(3).to_string())
for a in roles:
    s = sortie[a]["shap_moyen_abs"]
    if s:
        print(f"\nSHAP moyen |valeur| — {a} ({sortie[a]['modele']}) :")
        print(pd.Series(s).sort_values(ascending=False).round(3).to_string())
print("\nFigures dans reports/figures/")