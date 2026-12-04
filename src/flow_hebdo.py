"""Flux Prefect hebdomadaire : récupère les nouveaux fichiers AMMC, relance le pipeline, contrôle le résultat.

  python src/flow_hebdo.py                 # une exécution immédiate
  python src/flow_hebdo.py --no-download   # sans téléchargement (pipeline seul)
  python src/flow_hebdo.py --forcer        # recalcule même s'il n'y a aucun nouveau fichier
  python src/flow_hebdo.py --serve         # service planifié : chaque lundi à 06:00 (Africa/Casablanca)

Choix de conception :
- Seul le téléchargement a des nouvelles tentatives, et seulement pour une panne RÉSEAU (transitoire).
  Un garde-fou qualité, une erreur de code ou de données échoue tout de suite : relancer ne changerait rien.
- Rien de nouveau publié -> on s'arrête sans recalculer (pas de nouvelle version de modèle pour rien).
- Le flux ne fait ni `git commit` ni `dvc push` : un humain relit les résultats avant de les enregistrer.
- Si l'alias `production` change pendant l'exécution, le flux le signale clairement.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from prefect import flow, task
from prefect.schedules import Cron

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
from opcvm_parser import date_from_name

DELAIS = [int(x) for x in os.environ.get("OPCVM_RETRY_DELAYS", "60,300,900").split(",")]
SIGNES_RESEAU = re.compile(r"URLError|timed out|Temporary failure|Connection|Remote end closed|"
                           r"HTTP Error 5\d\d|Name or service not known|getaddrinfo|Max retries", re.I)


class ErreurTransitoire(RuntimeError):
    """Panne réseau probable : cela vaut la peine de réessayer."""


class ErreurPermanente(RuntimeError):
    """Erreur qui se reproduira à l'identique : inutile de réessayer."""


def lancer(cmd):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, cwd=RACINE, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def seulement_transitoire(task, task_run, state):
    return isinstance(state.result(raise_on_failure=False), ErreurTransitoire)


def dates_presentes():
    dates = set()
    for f in (RACINE / "data" / "raw").glob("*"):
        try:
            d = date_from_name(f.name)
            if d:
                dates.add(d)
        except Exception:
            pass
    return dates


def version_production():
    """(version, candidat) de l'alias @production, ou None si le registre est illisible."""
    try:
        import mlflow
        import yaml
        from mlflow import MlflowClient
        P = yaml.safe_load(open(RACINE / "params.yaml", encoding="utf-8"))
        mlflow.set_tracking_uri(P["mlflow"]["tracking_uri"])
        mv = MlflowClient().get_model_version_by_alias(P["registry"]["nom_modele"], "production")
        return int(mv.version), mv.tags.get("candidat", "?")
    except Exception:
        return None


@task(name="telecharger", retries=len(DELAIS), retry_delay_seconds=DELAIS, retry_condition_fn=seulement_transitoire)
def telecharger(annees):
    code, sortie = lancer([sys.executable, "src/download.py", *map(str, annees)])
    if code != 0:
        exc = ErreurTransitoire if SIGNES_RESEAU.search(sortie) else ErreurPermanente
        raise exc(f"download.py a échoué (code {code}) :\n{sortie.strip()[-600:]}")
    return sortie


@task(name="pipeline")      # pas de nouvelle tentative : une erreur ici est déterministe
def pipeline(commande):
    code, sortie = lancer(shlex.split(commande))
    if code != 0:
        raise ErreurPermanente(f"« {commande} » a échoué (code {code}) :\n{sortie.strip()[-900:]}")
    return sortie


@flow(name="opcvm-flux-hebdo", log_prints=True)
def flux_hebdo(annees: Optional[list[int]] = None, commande_pipeline: str = "dvc repro",
               telecharger_actif: bool = True, forcer: bool = False):
    os.chdir(RACINE)
    annees = annees or [2026]
    avant = version_production()
    if telecharger_actif:
        deja = dates_presentes()
        telecharger(annees)
        nouvelles = sorted(dates_presentes() - deja)
        if not nouvelles and not forcer:
            print("Aucun nouveau fichier publié : rien à recalculer.")
            return {"statut": "rien_de_nouveau"}
        print(f"{len(nouvelles)} nouveau(x) fichier(s) : {', '.join(str(d) for d in nouvelles) or '(forcé)'}")
    pipeline(commande_pipeline)

    apres = version_production()
    res = {"statut": "ok", "production_avant": avant, "production_apres": apres}
    cmp_path = RACINE / "reports" / "comparison.json"
    if cmp_path.exists():
        c = json.load(open(cmp_path, encoding="utf-8"))
        res["verdict"] = c["verdict"]
        print(f"Verdict de la comparaison : {c['verdict']} ({c['raison']})")
        print(f"Erreur sur le test : {c['production']['test_mae_pct']:.3f} (naïf : {c['reference_naive_test_mae_pct']:.3f})")
    if avant and apres and avant[0] != apres[0]:
        print(f"ATTENTION : l'alias production a changé : v{avant[0]} ({avant[1]}) -> v{apres[0]} ({apres[1]}). "
              "À valider à la main avant de reconstruire l'image Docker.")
    else:
        print(f"Production inchangée : {apres}.")
    print("Rien n'est commité : relis les résultats, puis git add dvc.lock reports/ et git commit.")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="service planifié (lundi 06:00, Africa/Casablanca)")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--forcer", action="store_true")
    ap.add_argument("--commande", default="dvc repro")
    a = ap.parse_args()
    if a.serve:
        flux_hebdo.serve(name="opcvm-hebdo", schedule=Cron("0 6 * * 1", timezone="Africa/Casablanca"))
    else:
        flux_hebdo(commande_pipeline=a.commande, telecharger_actif=not a.no_download, forcer=a.forcer)