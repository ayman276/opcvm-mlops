import numpy as np
import pandas as pd

NUM_FEATURES = ["cible_t", "cible_t-1", "cible_t-2", "perf_indice_t", "part_marche_t",
                "fin_trimestre_suiv", "fin_mois_suiv"]
CAT_FEATURE = "categorie"
FEATURES = NUM_FEATURES + [CAT_FEATURE]


def _calendrier(dates):
    """Pour chaque date t : la semaine suivante (t, t+7] contient-elle une fin de mois / de trimestre ?
    C'est connu à l'avance (calendrier), donc autorisé."""
    rows = {}
    for t in dates:
        days = pd.date_range(t + pd.Timedelta(days=1), t + pd.Timedelta(days=7))
        veille = days + pd.Timedelta(days=1)
        fin_mois = (veille.day == 1)                       # d est le dernier jour du mois
        fin_trim = fin_mois & np.isin(days.month, [3, 6, 9, 12])
        rows[t] = (int(fin_mois.any()), int(fin_trim.any()))
    return rows


def build(flux, max_jours=11):
    d = flux.sort_values(["categorie", "date"]).reset_index(drop=True).copy()
    d["actif_prec"] = d.actif_net / (1 + d.var_actif_hebdo / 100)       # actif de la période précédente
    d["cible_t"] = 100 * d.collecte_nette / d.actif_prec                # collecte nette / actif net, en %
    d["lien_ok"] = d.jours_periode <= max_jours                         # période finissant à ce fichier : normale ?
    g = d.groupby("categorie")

    # retards : valables seulement si TOUS les liens entre les fichiers concernés sont normaux
    ok1 = d.lien_ok
    ok2 = d.lien_ok & g.lien_ok.shift(1, fill_value=False)
    d["cible_t-1"] = g.cible_t.shift(1).where(ok1)
    d["cible_t-2"] = g.cible_t.shift(2).where(ok2)

    # cible : la valeur du fichier suivant, seulement si le lien t -> t+1 est normal
    d["y"] = g.cible_t.shift(-1).where(g.lien_ok.shift(-1, fill_value=False))
    d["y_reguliere"] = g.jours_periode.shift(-1).eq(7)                  # semaine suivante de durée normale ?

    d["perf_indice_t"] = d.var_indice_hebdo.fillna(0)                   # Contractuel n'a pas d'indice
    d["part_marche_t"] = 100 * d.actif_net / d.groupby("date").actif_net.transform("sum")
    cal = _calendrier(sorted(d.date.unique()))
    d["fin_mois_suiv"] = d.date.map(lambda t: cal[t][0])
    d["fin_trimestre_suiv"] = d.date.map(lambda t: cal[t][1])
    return d


def dataset(flux, max_jours=11):
    """Lignes utilisables : cible et variables toutes présentes."""
    d = build(flux, max_jours)
    return d.dropna(subset=NUM_FEATURES + ["y"]).reset_index(drop=True)