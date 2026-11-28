import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from opcvm_parser import date_from_name

BASE = "https://data.gov.ma/data"
OUT = Path("data/raw")
UA = {"User-Agent": "Mozilla/5.0 (projet-ecole-mlops)"}


def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        b = r.read()
    return b if binary else b.decode("utf-8", "replace")


def resources_api(slug):
    """Méthode 1 : API CKAN -> liste de (nom, url)."""
    js = json.loads(get(f"{BASE}/api/3/action/package_show?id={slug}"))
    return [(r.get("name") or "", r["url"]) for r in js["result"]["resources"]]


def resources_html(slug):
    """Méthode 2 (secours) : lire la page du jeu de données, puis chaque page de ressource."""
    page = get(f"{BASE}/dataset/{slug}")
    ids = list(dict.fromkeys(re.findall(rf"/dataset/{slug}/resource/([0-9a-f\-]{{36}})", page)))
    out = []
    for rid in ids:
        rp = get(f"{BASE}/dataset/{slug}/resource/{rid}")
        m = re.search(r'href="(https?://[^"]+/download/[^"]+\.xlsx?)"', rp, re.I)
        if m:
            out.append(("", m.group(1)))
    return out


def list_resources(slug):
    try:
        res = resources_api(slug)
        if res:
            return res
    except Exception as e:
        print(f"  (API indisponible : {e!r} -> méthode de secours)")
    return resources_html(slug)


def main(years):
    OUT.mkdir(parents=True, exist_ok=True)
    have = set()
    for p in OUT.glob("*.xls*"):
        try:
            have.add(date_from_name(p))
        except ValueError:
            pass
    new = skipped = 0
    for y in years:
        slug = f"stat-hebdo-opcvm-{y}"
        print(f"== {slug}")
        res = list_resources(slug)
        print(f"  {len(res)} ressource(s) trouvée(s)")
        for name, url in res:
            fname = urllib.parse.unquote(url.rsplit("/", 1)[-1])
            if not re.search(r"\.xlsx?$", fname, re.I):
                continue
            try:
                d = date_from_name(fname)
            except ValueError:
                print("  ignoré (pas de date dans le nom) :", fname); continue
            if d in have:
                skipped += 1; continue
            (OUT / fname).write_bytes(get(url, binary=True))
            have.add(d); new += 1
            print("  téléchargé :", fname)
    print(f"\nTerminé : {new} nouveau(x) fichier(s), {skipped} déjà présent(s). Total dates dans {OUT} : {len(have)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["2026"])