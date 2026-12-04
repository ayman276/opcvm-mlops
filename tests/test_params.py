"""params.yaml doit contenir toutes les sections lues par le code (évite un échec tardif en plein pipeline)."""
from pathlib import Path

import yaml

P = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "params.yaml", encoding="utf-8"))


def test_sections_presentes():
    for section in ("data", "split", "seed", "mlflow", "flaml", "gate", "registry", "comparaison", "explication"):
        assert section in P, f"section manquante dans params.yaml : {section}"


def test_valeurs_coherentes():
    assert P["split"]["val_semaines"] > 0 and P["split"]["test_semaines"] > 0
    assert 0 < P["flaml"]["holdout_ratio"] < 1
    assert P["data"]["max_jours_periode_lag"] >= 7
    assert set(P["comparaison"]["explicabilite"]) >= {"mediane", "ridge", "flaml"}