"""Préparation commune (découpage par dates + matrice de variables) pour les étapes de comparaison et d'explication."""
import re
import unicodedata

import pandas as pd

from features import CAT_FEATURE, NUM_FEATURES, dataset


def slug(s):
    return re.sub(r"\W+", "_", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()).strip("_")


def prepare(P):
    """Renvoie train, val, test (DataFrames) et la fonction X_of(df) -> matrice envoyée aux modèles."""
    flux = pd.read_csv(P["data"]["flux"], parse_dates=["date"])
    data = dataset(flux, P["data"]["max_jours_periode_lag"])
    dates = sorted(data.date.unique())
    nv, nt = P["split"]["val_semaines"], P["split"]["test_semaines"]
    val_d, test_d = dates[-(nt + nv):-nt], dates[-nt:]
    train = data[data.date < val_d[0]].sort_values(["date", CAT_FEATURE])
    val = data[data.date.isin(val_d)]
    test = data[data.date.isin(test_d)]
    cats = sorted(train[CAT_FEATURE].unique())

    def X_of(df):
        X = df[NUM_FEATURES].copy()
        for c in cats:
            X["cat_" + slug(c)] = (df[CAT_FEATURE] == c).astype(int)
        return X

    return train, val, test, X_of