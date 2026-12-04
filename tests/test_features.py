"""Tests de la construction des variables : surtout l'ABSENCE DE FUITE (aucune info du futur dans les variables)."""
import numpy as np
import pandas as pd
import pytest

from features import NUM_FEATURES, _calendrier, build, dataset


def faux_flux(n=8):
    """2 catégories, n vendredis consécutifs, données déterministes."""
    dates = pd.date_range("2026-01-02", periods=n, freq="7D")
    lignes = []
    for cat, base in (("A", 1000.0), ("B", 3000.0)):
        for i, d in enumerate(dates):
            lignes.append({"date": d, "categorie": cat, "actif_net": base + 10 * i, "var_actif_hebdo": 0.5,
                           "collecte_nette": (-1) ** i * (5 + i), "jours_periode": 7, "var_indice_hebdo": 0.1})
    return pd.DataFrame(lignes)


def test_la_cible_est_la_valeur_de_la_semaine_suivante():
    d = build(faux_flux()).sort_values(["categorie", "date"])
    for _, g in d.groupby("categorie"):
        g = g.reset_index(drop=True)
        assert np.allclose(g.y[:-1], g.cible_t[1:])           # y(t) = cible_t de t+1
        assert np.isnan(g.y.iloc[-1])                         # la dernière semaine n'a pas de futur


def test_aucune_fuite_du_futur():
    """Changer les données de la DERNIÈRE semaine ne doit modifier aucune variable des semaines précédentes."""
    f1 = faux_flux()
    f2 = f1.copy()
    derniere = f2.date == f2.date.max()
    f2.loc[derniere, ["collecte_nette", "actif_net"]] = [9999.0, 123456.0]
    a, b = build(f1), build(f2)
    avant = a.date < a.date.max()
    pd.testing.assert_frame_equal(a.loc[avant, NUM_FEATURES].reset_index(drop=True),
                                  b.loc[b.date < b.date.max(), NUM_FEATURES].reset_index(drop=True))


def test_retards_masques_apres_un_trou():
    """Un fichier manquant (écart de 14 jours) invalide les retards qui le traversent et la cible qui y mène."""
    f = faux_flux()
    f.loc[f.date == pd.Timestamp("2026-01-23"), "jours_periode"] = 14      # le 16/01 manque
    d = build(f).sort_values(["categorie", "date"]).reset_index(drop=True)
    a = d[d.categorie == "A"].set_index("date")
    assert np.isnan(a.loc["2026-01-23", "cible_t-1"])                       # le retard 1 traverse le trou
    assert np.isnan(a.loc["2026-01-30", "cible_t-2"])                       # le retard 2 aussi
    assert np.isnan(a.loc["2026-01-16", "y"])                               # la cible du 16/01 passe par le trou
    assert not np.isnan(a.loc["2026-02-13", "cible_t-2"])                   # loin du trou : normal


def test_dataset_ne_garde_que_des_lignes_completes():
    d = dataset(faux_flux())
    assert not d[NUM_FEATURES + ["y"]].isna().any().any()
    assert len(d) > 0


@pytest.mark.parametrize("date, fin_mois, fin_trimestre", [
    ("2026-01-09", 0, 0),
    ("2026-01-23", 0, 0),
    ("2026-01-30", 1, 0),      # la semaine suivante contient le 31 janvier : fin de mois, pas de trimestre
    ("2026-03-27", 1, 1),      # contient le 31 mars : fin de mois ET de trimestre
])
def test_calendrier_fin_de_mois_et_de_trimestre(date, fin_mois, fin_trimestre):
    t = pd.Timestamp(date)
    assert _calendrier([t])[t] == (fin_mois, fin_trimestre)


def test_parts_de_marche_somment_100():
    d = build(faux_flux())
    assert np.allclose(d.groupby("date").part_marche_t.sum(), 100)