import pandas as pd

d = pd.read_csv("data/processed/flux.csv", parse_dates=["date"])
t = d.groupby("date").agg(souscriptions=("souscriptions", "sum"), rachats=("rachats", "sum"),
                          jours=("jours_periode", "first"))
t["jour"] = t.index.day_name().str[:3]
t["volume_mds"] = (t.souscriptions + t.rachats) / 1e9
t["x_mediane"] = t.volume_mds / t.volume_mds.median()
t["x_attendu"] = t.jours / 7            # si le volume est proportionnel au nombre de jours
print(t[["jour", "jours", "volume_mds", "x_mediane", "x_attendu"]].round(2).to_string())
atyp = t[t.jours != 7]
print(f"\n{len(atyp)} semaines à durée != 7 jours")
print("corrélation x_mediane / x_attendu sur ces semaines :", round(atyp.x_mediane.corr(atyp.x_attendu), 2))