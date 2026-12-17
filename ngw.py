"""Nigeria Watch (NGW) loader, banditry label and LGA name matching.

Nigeria Watch exports (Full, Excel in English) are tab-separated text with an .xls name.
Each row is one fatal incident with state and LGA names but no coordinates, so events are
placed in LGAs by matching names to the OCHA boundary file.
"""
import csv
import difflib
import glob
import io
import re
import numpy as np
import pandas as pd

import config as C

COLS = ["id", "title", "desc", "start", "end", "duration", "state_id", "state", "lga_id", "lga", "place",
        "deaths", "deaths_exp", "protagonists", "f14", "f15", "f16", "f17"]


def _read(path):
    raw = open(path, "rb").read()
    if b"<html" in raw[:3000].lower():
        return None  # a saved web page, not an export
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("cp1252")
    rows = list(csv.reader(io.StringIO(txt, newline=""), delimiter="\t", quotechar='"'))
    d = pd.DataFrame([(r + [""] * 18)[:18] for r in rows[1:]], columns=COLS)
    d["source_file"] = path.split("/")[-1]
    return d


def load(folder):
    frames, skipped = [], []
    for f in sorted(glob.glob(str(folder) + "/*.xls")):
        d = _read(f)
        (frames.append(d) if d is not None else skipped.append(f))
    a = pd.concat(frames).drop_duplicates("id").reset_index(drop=True)
    a["event_date"] = pd.to_datetime(a["start"], errors="coerce")
    a["fatalities"] = pd.to_numeric(a["deaths"], errors="coerce").fillna(0)
    return a, skipped


# ----------------------------------------------------------------------------- banditry label
BANDIT_TEXT = r"\bbandit|rustl|cattle thie|cattle raid"
KIDNAP_TEXT = r"kidnap|abduct|ransom"
JIHADIST = r"boko haram|\biswap\b|islamic state|\bjas\b|ansaru|lakurawa|jihad|insurgen|islamic group"
SECURITY_LED = r"^(soldiers|troops|army|military|police|policemen|navy|air ?force|airstrike|jtf|cjtf|dss|operatives|security operatives|joint task force|vigilantes?|hunters)\b"
BANDIT_ZONES = ["Kaduna", "Katsina", "Kano", "Jigawa", "Kebbi", "Sokoto", "Zamfara",            # North-West
                "Niger", "Kwara", "Kogi", "Benue", "Plateau", "Nasarawa", "Federal Capital Territory"]  # North-Central


def label(a):
    a = a.copy()
    text = (a["title"] + " " + a["desc"]).str.lower()
    title = a["title"].str.strip().str.lower()
    steps = [("Nigeria Watch fatal incidents (exports merged, duplicates removed)", len(a))]
    a = a[(a.event_date >= C.START) & (a.event_date <= C.END)]
    _mn = ["January","February","March","April","May","June","July","August","September","October","November","December"]
    steps.append((f"Dated January {C.START[:4]} to {_mn[int(C.END[5:7]) - 1]} {C.END[:4]}", len(a)))
    text, title = text.loc[a.index], title.loc[a.index]
    bandit = text.str.contains(BANDIT_TEXT, regex=True)
    kidnap = text.str.contains(KIDNAP_TEXT, regex=True) & a["state_std"].isin(BANDIT_ZONES)
    cand = bandit | kidnap
    steps.append(("Mentions bandits or rustling anywhere, or kidnapping in the North-West/North-Central", int(cand.sum())))
    jihad = text.str.contains(JIHADIST, regex=True) | a["f15"].str.contains("islamic", case=False)
    steps.append(("Jihadist actors removed (Boko Haram, ISWAP, Ansaru, Lakurawa)", int((cand & ~jihad).sum())))
    sec = title.str.contains(SECURITY_LED, regex=True)
    keep = cand & ~jihad & ~sec
    steps.append(("Operations initiated by security forces or vigilantes removed", int(keep.sum())))
    excluded_near = a[cand & (jihad | sec)]
    return a[keep].copy(), steps, excluded_near


# ----------------------------------------------------------------------------- LGA matching
def _norm(s):
    s = str(s).lower().replace("&", "and")
    s = re.sub(r"\b(lga|local government( area)?|municipal council|council)\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


STATE_FIX = {"FCT (Abuja)": "Federal Capital Territory", "Nassarawa": "Nasarawa", "Akwa-Ibom": "Akwa Ibom"}
LGA_FIX = {  # Nigeria Watch spelling -> OCHA spelling (normalised keys), checked by hand
    ("Abia", "osisioma"): "osisiomangwa", ("Kogi", "kotonkarfe"): "kogi", ("Kogi", "anpka"): "ankpa",
    ("Delta", "ikanorth"): "ikanortheast", ("Enugu", "agwu"): "awgu", ("Ogun", "ogunwaterfront"): "ogunwaterside",
    ("Imo", "ahiazu"): "ahiazumbaise", ("Ekiti", "gbonyin"): "aiyekiregbonyin", ("Adamawa", "gayuk"): "guyuk",
    ("Gombe", "kwani"): "kwami", ("Kano", "nassarawa"): "nasarawa",
}


def match_lgas(a, lga):
    a = a.copy()
    a["state_std"] = a["state"].map(lambda s: STATE_FIX.get(s, s))
    ref = lga[[C.LGA_ID, C.LGA_NAME, C.STATE_NAME]].copy()
    ref["key"] = ref[C.LGA_NAME].map(_norm)
    by_state = {s: dict(zip(g["key"], g[C.LGA_ID])) for s, g in ref.groupby(C.STATE_NAME)}
    cache, how = {}, {}
    def find(state, name):
        k = (state, name)
        if k in cache: return cache[k]
        table = by_state.get(state, {})
        first = str(name).split(",")[0]                   # multi-LGA entries: first LGA named
        first = re.sub(r"\(.*?\)", "", first)               # "Bassa (Plateau)" -> "Bassa"
        key = _norm(first)
        key = LGA_FIX.get((state, key), key)
        code, method = table.get(key), "exact"
        if code is None and "/" in name:  # "Ado-Odo/Ota" style names are single LGAs in OCHA too
            code = table.get(_norm(name.replace("/", "")))
        if code is None and table:
            m = difflib.get_close_matches(key, list(table), n=1, cutoff=0.82)
            if m: code, method = table[m[0]], "fuzzy"
        if code is None: method = "unmatched"
        cache[k], how[k] = code, method
        return code
    a[C.LGA_ID] = [find(s, n) for s, n in zip(a["state_std"], a["lga"])]
    a[C.STATE_NAME] = a["state_std"]
    report = pd.Series(how).value_counts().to_dict()
    unmatched = a[a[C.LGA_ID].isna()].groupby(["state_std", "lga"]).size().sort_values(ascending=False)
    fuzzy = {k: cache[k] for k, v in how.items() if v == "fuzzy"}
    return a, report, unmatched, fuzzy


def validation_sample(events, excluded, n_in=200, n_out=100, seed=2026):
    cols = ["id", "event_date", "state", "lga", "title", "desc", "fatalities"]
    s1 = events.sample(min(n_in, len(events)), random_state=seed)[cols].assign(in_label=1)
    s2 = excluded.sample(min(n_out, len(excluded)), random_state=seed)[cols].assign(in_label=0)
    out = pd.concat([s1, s2]).sample(frac=1, random_state=seed)
    out["is_banditry"] = ""
    return out
