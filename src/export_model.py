"""Exporte le modèle de l'alias @production du registre vers un dossier local (model_export/) pour l'image Docker.
Le conteneur n'a pas accès à mlflow.db : on lui donne UNE copie figée du modèle, avec sa signature et la liste exacte
de ses dépendances (requirements.txt écrit par MLflow). Usage : python src/export_model.py
"""
import json
import shutil
import sys
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
NAME = P["registry"]["nom_modele"]
mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
mv = MlflowClient().get_model_version_by_alias(NAME, "production")

dest = Path("model_export")
if dest.exists():
    shutil.rmtree(dest)
mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{NAME}@production", dst_path=str(dest))
# download_artifacts peut créer un sous-dossier ; on veut MLmodel à la racine de model_export/
if not (dest / "MLmodel").exists():
    sous = [p for p in dest.iterdir() if (p / "MLmodel").exists()]
    if not sous:
        sys.exit("MLmodel introuvable dans l'export.")
    for f in sous[0].iterdir():
        shutil.move(str(f), dest / f.name)
    sous[0].rmdir()

info = {"modele": NAME, "version": int(mv.version), "candidat": mv.tags.get("candidat", "?"), "alias": "production"}
json.dump(info, open(dest / "export_info.json", "w", encoding="utf-8"), indent=2)
req = (dest / "requirements.txt").read_text(encoding="utf-8") if (dest / "requirements.txt").exists() else "(absent)"
print(f"Export : {NAME} v{mv.version} ({info['candidat']}) -> {dest}/")
print("Fichiers :", ", ".join(sorted(p.name for p in dest.iterdir())))
print("\nDépendances figées par MLflow (utilisées par le Dockerfile) :\n" + req)