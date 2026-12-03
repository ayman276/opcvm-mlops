"""Étape 'compare' : compare les deux finalistes du registre sur QUATRE axes, puis décide.

  production = modèle de l'alias @production      staging = modèle de l'alias @staging
Axes : score (MAE sur le TEST, ouvert ici pour la 1re fois), latence (p95), taille, explicabilité.
Règle de décision, fixée à l'avance : le challenger (staging) ne remplace la production que s'il
GAGNE sur le score (écart > tolérance) ET perd sur au plus un autre axe. Sinon la production reste.
Le test sert à RAPPORTER la performance attendue ; il ne sert pas à re-choisir un modèle.
Usage : python src/compare_models.py
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_FEATURE
from prep import prepare

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
C = P["comparaison"]
NAME = P["registry"]["nom_modele"]
mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mlflow.set_experiment(P["mlflow"]["experiment"])
client = MlflowClient()

train, val, test, X_of = prepare(P)
Xte = X_of(test)
print(f"test : {test.date.nunique()} semaines, {len(test)} lignes ({pd.Timestamp(test.date.min()).date()} -> {pd.Timestamp(test.date.max()).date()})")

roles = {}
for alias in ("production", "staging"):
    mv = client.get_model_version_by_alias(NAME, alias)
    roles[alias] = {"version": int(mv.version), "candidat": mv.tags.get("candidat", "?"), "uri": f"models:/{NAME}@{alias}"}
if roles["production"]["version"] == roles["staging"]["version"]:
    sys.exit("production et staging pointent sur la même version : rien à comparer.")


def mae(df, pred):
    return float((df.y - pred).abs().mean())


def mae_mds(df, pred):
    return float(((df.y - pred).abs() * df.actif_net / 100).mean() / 1e9)


def latence(model, row, n):
    for _ in range(10):                       # échauffement
        model.predict(row)
    t = []
    for _ in range(n):
        s = time.perf_counter()
        model.predict(row)
        t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


def taille_ko(uri):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp))
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1024


res = {}
for alias, r in roles.items():
    model = mlflow.pyfunc.load_model(r["uri"])                  # chargé PAR ALIAS
    pred = np.asarray(model.predict(Xte), float)
    med, p95 = latence(model, Xte.iloc[[0]], C["n_appels_latence"])
    res[alias] = {"modele": r["candidat"], "version": r["version"],
                  "test_mae_pct": mae(test, pred), "test_mae_mds_mad": mae_mds(test, pred),
                  "latence_mediane_ms": med, "latence_p95_ms": p95, "taille_ko": taille_ko(r["uri"]),
                  "explicabilite_rang": C["explicabilite"].get(r["candidat"], 3)}
naive = mae(test, test["cible_t"])

# ---------------------------------------------------------------- les quatre axes (plus petit = mieux)
axes = {"score": ("test_mae_pct", C["tolerance_score_pct"]), "latence": ("latence_p95_ms", C["tolerance_autres_pct"]),
        "taille": ("taille_ko", C["tolerance_autres_pct"]), "explicabilite": ("explicabilite_rang", 0)}
vainqueurs = {}
for axe, (cle, tol) in axes.items():
    a, b = res["production"][cle], res["staging"][cle]
    if abs(a - b) <= max(a, b) * tol / 100 + 1e-12:
        vainqueurs[axe] = "égalité"
    else:
        vainqueurs[axe] = "production" if a < b else "staging"

staging_gagne_score = vainqueurs["score"] == "staging"
axes_perdus = sum(v == "production" for k, v in vainqueurs.items() if k != "score")
remplace = staging_gagne_score and axes_perdus <= 1
verdict = ("REMPLACER la production par le staging" if remplace else "GARDER la production")
raison = ("le staging gagne sur le score" + f" et ne perd que sur {axes_perdus} autre(s) axe(s)") if remplace else (
    "le staging ne gagne pas sur le score au-delà de la tolérance" if not staging_gagne_score
    else f"le staging gagne sur le score mais perd sur {axes_perdus} autres axes")

out = {"reference_naive_test_mae_pct": naive, "production": res["production"], "staging": res["staging"],
       "vainqueurs": vainqueurs, "verdict": verdict, "raison": raison}
Path("reports").mkdir(exist_ok=True)
json.dump(out, open("reports/comparison.json", "w"), indent=2, ensure_ascii=False)

with mlflow.start_run(run_name="comparaison", tags={"etape": "comparaison"}):
    for alias, r in res.items():
        mlflow.log_metrics({f"{k}__{alias}": v for k, v in r.items() if isinstance(v, float)})
        mlflow.log_params({f"modele__{alias}": r["modele"], f"version__{alias}": r["version"]})
    mlflow.log_param("verdict", verdict)
    mlflow.log_artifact("reports/comparison.json")

# ---------------------------------------------------------------- affichage
rows = [("Score : erreur test (points de %)", "test_mae_pct", "{:.3f}"), ("Score : erreur test (Mds MAD)", "test_mae_mds_mad", "{:.3f}"),
        ("Latence médiane (ms)", "latence_mediane_ms", "{:.2f}"), ("Latence p95 (ms)", "latence_p95_ms", "{:.2f}"),
        ("Taille (Ko)", "taille_ko", "{:.1f}"), ("Explicabilité (1=lisible, 3=boîte noire)", "explicabilite_rang", "{}")]
tab = pd.DataFrame({"production": [f.format(res["production"][k]) for _, k, f in rows],
                    "staging": [f.format(res["staging"][k]) for _, k, f in rows]}, index=[n for n, _, _ in rows])
tab.loc["--- modèle"] = [f'{res["production"]["modele"]} (v{res["production"]["version"]})',
                         f'{res["staging"]["modele"]} (v{res["staging"]["version"]})']
print(f"\nRéférence : baseline naïve sur le test = {naive:.3f}\n")
print(tab.to_string())
print("\nVainqueur par axe :", vainqueurs)
print(f"\nDÉCISION : {verdict} ({raison})")