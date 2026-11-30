"""Step 3: company profile + activist filings from the SEC submissions API.

For each company: SIC industry code (mapped to a sector) and every Schedule 13D
(activist, 5%+ owner with intent to influence) filed about the company, with dates.

Output: data/cache/profiles.parquet, data/cache/activism.parquet
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from config import CACHE, SEC_UA

HEAD = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}
_lock = threading.Lock()
_last = [0.0]


def throttled_get(url):
    # SEC fair-access limit is 10 requests/second; stay under it.
    for attempt in range(4):
        with _lock:
            wait = 0.13 - (time.time() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
        try:
            r = requests.get(url, headers=HEAD, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch(cik):
    j = throttled_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if not j:
        return None, []
    prof = {"cik": cik, "sic": j.get("sic"), "sic_desc": j.get("sicDescription"),
            "entity_name": j.get("name"), "state": j.get("stateOfIncorporation"),
            "fy_end": j.get("fiscalYearEnd"), "category": j.get("category")}
    rec = j.get("filings", {}).get("recent", {})
    acts = []
    for form, date in zip(rec.get("form", []), rec.get("filingDate", [])):
        if form.replace("SCHEDULE", "SC").startswith("SC 13D"):
            acts.append({"cik": cik, "form": form, "date": date})
    return prof, acts


def main():
    uni = pd.read_parquet(CACHE / "universe.parquet")
    profs, acts = [], []
    with ThreadPoolExecutor(6) as ex:
        for i, (p, a) in enumerate(ex.map(fetch, uni["cik"].tolist())):
            if p:
                profs.append(p)
            acts += a
            if i % 500 == 0:
                print(i, "/", len(uni))
    pd.DataFrame(profs).to_parquet(CACHE / "profiles.parquet", index=False)
    a = pd.DataFrame(acts, columns=["cik", "form", "date"])
    a["date"] = pd.to_datetime(a["date"])
    a.to_parquet(CACHE / "activism.parquet", index=False)
    print("profiles:", len(profs), "13D filings:", len(a))


if __name__ == "__main__":
    main()
