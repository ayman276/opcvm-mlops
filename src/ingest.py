import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from opcvm_parser import CATS, parse_folder

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
df, errors = parse_folder(raw)

# --- barrières de qualité (arrêt si non respectées)
if errors:
    sys.exit(f"Fichiers illisibles : {errors}")
tot = df[df.categorie == "TOTAL"]
if tot.date.duplicated().any():
    sys.exit("Dates en double : " + str(tot[tot.date.duplicated()].date.dt.date.tolist()))
c = df[df.categorie.isin(CATS)].copy()
if (c.groupby("date").categorie.nunique() < len(CATS)).any():
    sys.exit("Semaine avec catégorie manquante")
s = c.groupby("date")[["actif_net", "souscriptions", "rachats"]].sum()
ecart = (s - tot.set_index("date")[["actif_net", "souscriptions", "rachats"]]).abs().max().max()
if ecart > 1e3:  # tolérance 1000 MAD
    sys.exit(f"Somme des catégories != TOTAL (écart {ecart:,.0f} MAD)")

# --- avertissements (on continue, mais on le dit)
d = pd.Series(sorted(c.date.unique()))
trous = d[d.diff().dt.days.fillna(7) != 7]
if len(trous):
    print(f"ATTENTION : {len(trous)} intervalle(s) != 7 jours, avant :", [x.date().isoformat() for x in trous])
nf = d[d.dt.weekday != 4]
if len(nf):
    print("ATTENTION : dates qui ne sont pas un vendredi :", [x.date().isoformat() for x in nf])

# --- table finale : on garde ce qui sert au modèle (niveaux, pas les variations ambiguës du fichier)
c = c.sort_values(["categorie", "date"])
c["jours_periode"] = c.groupby("categorie").date.diff().dt.days.fillna(7).astype(int)
cols = ["date", "categorie", "nb", "actif_net", "souscriptions", "rachats", "collecte_nette",
        "indice", "var_actif_hebdo", "var_indice_hebdo", "jours_periode"]
res = c[cols].reset_index(drop=True)
out.parent.mkdir(parents=True, exist_ok=True)
res.to_csv(out, index=False)
print(f"OK : {len(res)} lignes ({res.date.nunique()} semaines x {res.categorie.nunique()} catégories) -> {out}")