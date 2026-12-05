"""Concurs live între strategii de câte 11 numere, cu bancă fictivă (nu se pariază bani reali).

La fiecare extragere nouă:
  1. se completează rezultatul turei abia extrase;
  2. se „îngheață” numerele fiecărei strategii pentru tura următoare (scrise ÎNAINTE de extragere, nu se mai schimbă).

Strategii simple (din istoric): calde / reci pe ultimele 17, 51, 100, 300, 1000 de ture, 3 seturi fixe,
11 numere la întâmplare (noi la fiecare tură) și propunerile notebook-ului completate până la 11.
Strategii care schimbă din mers (aleg în fiecare tură una dintre cele 13 strategii din istoric):
  - „mereu pe cea mai bună recentă” (ultimele 20 de ture);
  - „rămâi până scade sub 55%, apoi treci pe cea mai bună” (ultimele 50);
  - „când trece de 55%, treci pe cea mai slabă” (ultimele 50).

Bancă fictivă: 1.000 lei, 10 lei pe tură, cota 1,73 (câștig net 7,30 lei; pierdere 10 lei).
Fișiere: concurs.csv (tură cu tură) și concurs_clasament.md (clasamentul curent).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "concurs.csv"
MD = ROOT / "concurs_clasament.md"
START = "2026-12-06 07:00"          # prima tură a concursului
K, N = 11, 20
BANCA, MIZA, COTA = 1000.0, 10.0, 1.73
WINDOWS = (17, 51, 100, 300, 1000)
FIXE = {"fixe 1": [1, 3, 4, 7, 9, 11, 12, 15, 17, 18, 20],
        "fixe 2": [2, 3, 5, 6, 8, 10, 13, 14, 16, 19, 20],
        "fixe 3": list(range(1, 12))}
META = {"schimbă: mereu pe cea mai bună (20)": ("best", 20),
        "schimbă: sub 55% → cea mai bună (50)": ("drop", 50),
        "schimbă: peste 55% → cea mai slabă (50)": ("contra", 50)}


def _load():
    h = pd.read_csv(ROOT / "history.csv", dtype=str)
    slots = (h.Date + " " + h.Time).tolist()
    x = h["Drawn Number"].astype(int).to_numpy()
    lg = pd.read_csv(ROOT / "predictions_log.csv", dtype=str)
    lg = lg[lg.k == "9"].drop_duplicates("slot", keep="last").set_index("slot").propuneri
    return slots, x, lg


def _next_slot(last):
    d = pd.Timestamp(last)
    d = d + pd.Timedelta(hours=1) if d.hour < 23 else (d + pd.Timedelta(days=1)).replace(hour=7)
    return f"{d:%Y-%m-%d %H:%M}"


def _base_sets(x, t):
    """Numerele strategiilor din istoric pentru tura t (folosește doar x[:t])."""
    out = {}
    for w in WINDOWS:
        c = np.bincount(x[max(0, t - w):t] - 1, minlength=N).astype(float)
        last = np.full(N, -1.0)                            # la egalitate: cel ieșit mai recent (calde) / mai demult (reci)
        for i, v in enumerate(x[max(0, t - w):t]):
            last[v - 1] = i
        out[f"calde {w}"] = sorted((np.lexsort((-last, -c))[:K] + 1).tolist())
        out[f"reci {w}"] = sorted((np.lexsort((last, c))[:K] + 1).tolist())
    out.update({k: sorted(v) for k, v in FIXE.items()})
    return out


def _base_hits(x, t0, t1):
    """Matricea nimeririlor (strategie × tură) pentru turele [t0, t1)."""
    names = list(_base_sets(x, t0))
    H = np.zeros((len(names), t1 - t0), bool)
    for t in range(t0, t1):
        sets = _base_sets(x, t)
        H[:, t - t0] = [x[t] in sets[k] for k in names]
    return names, H


def _meta_choices(names, H, t0, upto):
    """Ce strategie alege fiecare regulă de schimbare la turele t0+…; H are coloane de la t0 − 1000."""
    off = 1000
    res = {}
    for m, (kind, W) in META.items():
        cur, ch = 0, []
        for t in range(off, off + upto + 1):
            rec = H[:, t - W:t].mean(1)
            if kind == "best":
                cur = int(np.argmax(rec))
            elif kind == "drop" and rec[cur] < 0.55:
                cur = int(np.argmax(rec))
            elif kind == "contra" and rec[cur] > 0.55:
                cur = int(np.argmin(rec))
            ch.append(names[cur])
        res[m] = ch
    return res


def _random_set(slot):
    rng = np.random.default_rng(int(pd.Timestamp(slot).value // 10**9))   # aceeași tură → aceleași numere
    return sorted((rng.choice(N, K, replace=False) + 1).tolist())


def _fill11(nums, before):
    nums = list(dict.fromkeys(int(v) for v in nums))[:K]
    freq = np.bincount(np.asarray(before[-100:], int), minlength=N + 1)[1:]
    nums += [int(v) for v in np.argsort(-freq, kind="stable") + 1 if v not in nums][:K - len(nums)]
    return sorted(nums)


def update():
    """Completează rezultatele și îngheață numerele pentru turele noi (inclusiv tura următoare). Întoarce câte ture noi."""
    slots, x, lg = _load()
    n = len(x)
    nxt = _next_slot(slots[-1])
    allslots = slots + [nxt]
    df = pd.read_csv(CSV, dtype=str) if CSV.exists() else pd.DataFrame(
        columns=["slot", "strategie", "alege", "numere", "iesit", "nimerit"])
    done = set(df.slot)
    if START not in allslots:                                  # concursul n-a început încă
        df.to_csv(CSV, index=False)
        MD.write_text(_ranking_md(df))
        return 0
    s0 = allslots.index(START)
    targets = [t for t in range(s0, n + 1) if allslots[t] not in done]
    rows = []
    if targets:
        names, H = _base_hits(x, s0 - 1000, n)                   # nimeririle până la ultima extragere
        H = np.hstack([H, np.zeros((len(names), 1), bool)])       # coloană goală pentru tura următoare
        meta = _meta_choices(names, H, s0, n - s0)
        for t in targets:
            slot = allslots[t]
            base = _base_sets(x, t)
            strat = dict(base)
            strat["la întâmplare"] = _random_set(slot)
            if slot in lg.index:
                strat["propunerile notebook-ului (+2)"] = _fill11(lg[slot].split(), x[:t])
            for m in META:
                pick = meta[m][t - s0]
                rows.append([slot, m, pick, " ".join(map(str, base[pick]))])
            for k, v in strat.items():
                rows.append([slot, k, "", " ".join(map(str, v))])
    new = pd.DataFrame([r + ["", ""] for r in rows], columns=df.columns)
    df = pd.concat([df, new], ignore_index=True) if len(df) else new
    real = dict(zip(slots, map(str, x)))
    pend = (df.iesit.fillna("") == "") & df.slot.isin(real)
    df.loc[pend, "iesit"] = df.loc[pend, "slot"].map(real)
    df.loc[pend, "nimerit"] = [("da" if r in nums.split() else "nu")
                               for r, nums in zip(df.loc[pend, "iesit"], df.loc[pend, "numere"])]
    df.to_csv(CSV, index=False)
    MD.write_text(_ranking_md(df))
    return len(targets)


def _table(df):
    d = df[df.nimerit.isin(["da", "nu"])].copy()
    if not len(d):
        return None
    d["hit"] = d.nimerit == "da"
    out = []
    for s, g in d.groupby("strategie"):
        h = g.sort_values("slot").hit.to_numpy()
        cur = mx = 0
        for v in h:
            cur = 0 if v else cur + 1; mx = max(mx, cur)
        banca = BANCA + MIZA * ((COTA - 1) * h.sum() - (~h).sum())
        out.append((s, len(h), int(h.sum()), 100 * h.mean(), banca, mx, cur))
    return sorted(out, key=lambda r: -r[4])


def _ranking_md(df):
    tab = _table(df)
    L = ["# Concurs de strategii (11 numere, bancă fictivă)", "",
         f"Început: {START}. Bancă 1.000 lei, 10 lei pe tură, cota 1,73. Șansa pură: 55%; "
         "pierderea așteptată: ~0,49 lei pe tură.", ""]
    if not tab:
        return "\n".join(L + ["Încă nu s-a jucat nicio tură."]) + "\n"
    ture = tab[0][1]
    L.append(f"După {ture} ture (așteptat din hazard: ~{0.55 * ture:.0f} nimeriri, banca ~{BANCA - 0.485 * ture:,.0f} lei):")
    L += ["", "| Loc | Strategie | Nimeriri | Rata | Banca | Pauza max | Ratări acum |", "|---|---|---|---|---|---|---|"]
    for i, (s, nt, nh, r, b, mx, cur) in enumerate(tab, 1):
        L.append(f"| {i} | {s} | {nh}/{nt} | {r:.1f}% | {b:,.0f} | {mx} | {cur} |")
    return "\n".join(L) + "\n"


def message():
    """Mesajul zilnic (după extragerea de la 23:00)."""
    if not CSV.exists():
        return ""
    tab = _table(pd.read_csv(CSV, dtype=str))
    if not tab:
        return ""
    ture = tab[0][1]
    L = [f"🏁 Concurs strategii (11 numere, bancă fictivă) — după {ture} ture",
         f"Hazard: ~55%, banca așteptată ~{BANCA - 0.485 * ture:,.0f} lei", ""]
    for i, (s, nt, nh, r, b, mx, cur) in enumerate(tab, 1):
        L.append(f"{i}. {s}: {r:.1f}% · {b:,.0f} lei")
    return "\n".join(L)


if __name__ == "__main__":
    print(update(), "ture noi")
    print(MD.read_text())
