"""Appelle le modèle SERVI par `mlflow models serve` et affiche ses prédictions.
Usage : python src/test_service.py [port]      (le service doit tourner : voir les commandes du guide)
"""
import json
import sys
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from prep import prepare

port = sys.argv[1] if len(sys.argv) > 1 else "5001"
P = yaml.safe_load(open("params.yaml", encoding="utf-8"))
_, _, test, X_of = prepare(P)
X = X_of(test).head(3)
body = json.dumps({"dataframe_split": {"columns": list(X.columns), "data": X.values.tolist()}}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/invocations", data=body, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=30) as r:
    preds = json.loads(r.read())["predictions"]
for (_, row), p in zip(test.head(3).iterrows(), preds):
    print(f"{row['categorie']:<16} semaine du {row['date'].date()} : prédit {p:7.3f} %  | réel {row['y']:7.3f} %")