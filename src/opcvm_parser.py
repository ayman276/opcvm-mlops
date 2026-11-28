import re
from datetime import date
from pathlib import Path

import pandas as pd

CATS = ["Actions", "Contractuel", "Diversifiés", "Monétaire",
        "Obligations CT", "Obligations MLT"]
INDEX_CATS = [c for c in CATS if c != "Contractuel"]  # pas d'indice pour Contractuel


def norm_cat(x):
    """'Actions1' -> 'Actions', 'TOTAL'/'Total' -> 'TOTAL', espaces nettoyés."""
    if not isinstance(x, str):
        return None
    s = re.sub(r"\d+$", "", x.strip()).strip()
    return "TOTAL" if s.upper() == "TOTAL" else s


def date_from_name(path):
    m = re.search(r"(\d{2})\D?(\d{2})\D?(\d{4})", Path(path).stem)
    if not m:
        raise ValueError(f"Pas de date dans le nom : {path}")
    d, mo, y = map(int, m.groups())
    return date(y, mo, d)


def _find_rows(df, label):
    """Indices de lignes dont une cellule commence par `label`."""
    hits = []
    for i in range(len(df)):
        for v in df.iloc[i]:
            if isinstance(v, str) and v.strip().lower().startswith(label.lower()):
                hits.append(i)
                break
    return hits


def _block(df, header_row, stop_after=None):
    """Lit un tableau à partir de sa ligne d'en-tête jusqu'à la 1re ligne vide."""
    cols = [str(c).strip() if isinstance(c, str) else None for c in df.iloc[header_row]]
    rows = []
    for i in range(header_row + 1, len(df)):
        r = df.iloc[i]
        if r.isna().all():
            break
        rows.append(r.tolist())
    out = pd.DataFrame(rows, columns=range(df.shape[1]))
    return cols, out


def parse_file(path):
    df = pd.read_excel(path, header=None, sheet_name=0)
    d = date_from_name(path)
    # --- tableaux "Catégorie" : 1 actif net, 2 indices, 3 type d'actif
    cat_rows = _find_rows(df, "Catégorie")
    if len(cat_rows) < 4:
        raise ValueError(f"{path}: 4 tableaux attendus, {len(cat_rows)} trouvés")
    r_actif, r_idx, r_type, r_flux = cat_rows[:4]
    recs = {c: {} for c in CATS + ["TOTAL"]}

    cols, blk = _block(df, r_actif)
    ci = {n: j for j, n in enumerate(cols) if n}
    for _, row in blk.iterrows():
        c = norm_cat(row[ci["Catégorie"]])
        if c in recs:
            recs[c].update(nb=row[ci["Nombre OPCVM"]], actif_net=row[ci["Montant"]],
                           var_actif_hebdo=row[ci["Variation Hebdomadaire"]],
                           var_actif_mens=row[ci["Variation Mensuelle"]],
                           var_actif_ann=row[ci["Variation Annuelle"]])

    cols, blk = _block(df, r_idx)
    ci = {n: j for j, n in enumerate(cols) if n}
    for _, row in blk.iterrows():
        c = norm_cat(row[ci["Catégorie"]])
        if c in recs:
            recs[c].update(indice=row[ci["Indices"]],
                           var_indice_hebdo=row[ci["Variation Hebdomadaire"]],
                           var_indice_mens=row[ci["Variation Mensuelle"]],
                           var_indice_ann=row[ci["Variation Annuelle"]])

    # --- tableau flux : en-tête = catégories en colonnes, lignes "Volume de ..."
    hdr = df.iloc[r_flux]
    colcat = {j: norm_cat(v) for j, v in enumerate(hdr) if norm_cat(v) in recs}
    sub = rach = None
    for i in range(r_flux + 1, min(r_flux + 6, len(df))):
        first = next((v for v in df.iloc[i] if isinstance(v, str)), "")
        if first.lower().startswith("volume de souscriptions"):
            sub = df.iloc[i]
        elif first.lower().startswith("volume de rachats"):
            rach = df.iloc[i]
    if sub is None or rach is None:
        raise ValueError(f"{path}: lignes souscriptions/rachats introuvables")
    for j, c in colcat.items():
        recs[c].update(souscriptions=sub[j], rachats=rach[j])

    out = pd.DataFrame(recs).T.rename_axis("categorie").reset_index()
    out.insert(0, "date", pd.Timestamp(d))
    out["fichier"] = Path(path).name
    return out


def parse_folder(folder):
    parts, errors = [], []
    for p in sorted(Path(folder).glob("*.xls*")):
        try:
            parts.append(parse_file(p))
        except Exception as e:  # on ne s'arrête pas : on liste les fichiers en erreur
            errors.append((p.name, repr(e)))
    if not parts:
        raise SystemExit("Aucun fichier lu.")
    df = pd.concat(parts, ignore_index=True)
    num = [c for c in df.columns if c not in ("date", "categorie", "fichier")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df["collecte_nette"] = df["souscriptions"] - df["rachats"]
    return df.sort_values(["date", "categorie"]).reset_index(drop=True), errors