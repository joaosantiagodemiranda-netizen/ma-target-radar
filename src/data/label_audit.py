"""Label validation - how good is the SDC-free takeover label?

Three checks, all from public SEC data already downloaded in steps 1-4:

1. Corroboration (all labelled targets). For every completed-target event that
   produces a positive label in the panel, look in the firm's own SEC filing history
   (submissions.zip) for independent evidence filed between 30 days before the deal
   filing and 18 months after it:
     A  8-K Item 5.01  "Changes in Control of Registrant"      -> takeover confirmed
     B  Form 25 / Form 15 deregistration (no Item 5.01)         -> consistent with a takeover
     C  8-K Item 1.03  "Bankruptcy or Receivership"             -> likely false positive
     D  none of the above                                       -> unverified
2. Audit sample. 50 random positive events (fixed seed) with name, forms, evidence
   and acquirer, written to reports/tables/label_audit_sample.csv for manual review.
3. Known-deal test. Well-known completed and failed US deals of 2014-2019, with the
   outcome the label should produce (recall on completed deals, specificity on
   failed deals).

    python -m src.data.label_audit
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from src import config

WINDOW = (-30, config.DELIST_WINDOW_DAYS)
DEREG = {"25", "25-NSE", "15-12B", "15-12G", "15-15D"}
N_SAMPLE = 50
# manual review of the audit sample (EDGAR filings + press releases), committed with the code
VERDICTS = Path(__file__).resolve().parents[2] / "validation" / "label_audit_verdicts.csv"

# (EDGAR name prefix, year of first deal filing, deal completed?)
KNOWN_DEALS = [
    ("LINKEDIN", 2016, True), ("WHOLE FOODS MARKET", 2017, True),
    ("AETNA INC", 2018, True), ("MONSANTO CO", 2016, True),
    ("CELGENE CORP", 2019, True), ("RED HAT INC", 2018, True),
    ("EXPRESS SCRIPTS HOLDING", 2018, True), ("ROCKWELL COLLINS", 2017, True),
    ("ANADARKO PETROLEUM", 2019, True), ("WARNER MEDIA", 2017, True),
    ("ST JUDE MEDICAL", 2016, True), ("REYNOLDS AMERICAN", 2017, True),
    ("VALSPAR", 2016, True), ("LINEAR TECHNOLOGY", 2016, True),
    ("ALTERA CORP", 2015, True), ("EMC CORP", 2016, True),
    ("MEDIVATION", 2016, True), ("PANERA BREAD", 2017, True),
    ("TABLEAU SOFTWARE", 2019, True), ("SPRINT", 2018, True),
    # failed deals: the target kept filing -> label must be 0
    ("HUMANA INC", 2015, False), ("OFFICE DEPOT", 2015, False),
    ("RITE AID", 2016, False), ("AKORN", 2017, False),
    ("KLA CORP", 2016, False), ("ALLERGAN PLC", 2016, False),
]


def _evidence(h: pd.DataFrame, t: pd.Timestamp) -> dict:
    w = h[(h["date"] - t).dt.days.between(*WINDOW)]
    k8 = w[w["form"].str.startswith("8-K")]
    has = lambda item: k8["items"].str.contains(item, regex=False).any()
    ev = {"item_5_01": has("5.01"), "item_1_03": has("1.03"), "item_3_01": has("3.01"),
          "dereg": w["form"].isin(DEREG).any()}
    ev["evidence"] = ("C bankruptcy (1.03)" if ev["item_1_03"] else
                      "A change of control (5.01)" if ev["item_5_01"] else
                      "B deregistered (Form 25/15)" if ev["dereg"] else
                      "D unverified")
    return ev


def _member_index(z: zipfile.ZipFile) -> dict[int, list[str]]:
    idx: dict[int, list[str]] = {}
    for n in z.namelist():
        if n.startswith("CIK"):
            idx.setdefault(int(n[3:13]), []).append(n)
    return idx


def run() -> dict[str, pd.DataFrame]:
    P, T = config.PROCESSED, config.TABLES
    panel = pd.read_parquet(P / "panel.parquet", columns=["cik", "date", "y", "days_to_event"])
    events = pd.read_parquet(P / "events.parquet")
    comp = pd.read_parquet(P / "companies.parquet", columns=["cik", "name"])
    acq = pd.read_parquet(P / "acquirers.parquet")

    pos = panel[panel["y"] == 1].copy()
    pos["event_date"] = pos["date"] + pd.to_timedelta(pos["days_to_event"], unit="D")
    tgt = (pos[["cik", "event_date"]].drop_duplicates()
           .merge(events, on=["cik", "event_date"], how="left")
           .merge(comp, on="cik", how="left"))

    z = zipfile.ZipFile(config.RAW / "submissions.zip")
    members = _member_index(z)
    hist = lambda cik: _history_from(z, members.get(int(cik), []))

    rows = [_evidence(hist(r.cik), r.event_date) for r in tgt.itertuples()]
    tgt = pd.concat([tgt.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    summary = (tgt["evidence"].value_counts().rename("n").to_frame()
               .assign(share=lambda d: d["n"] / d["n"].sum()).sort_index())
    summary.loc["All labelled target events"] = [len(tgt), 1.0]
    summary.to_csv(T / "label_corroboration.csv")
    print("Label corroboration (all positive events):\n" + summary.round(3).to_string())

    # ---- audit sample with acquirer names
    a = (acq.merge(comp.rename(columns={"cik": "acquirer_cik", "name": "acquirer"}),
                   on="acquirer_cik", how="left")
         .groupby("target_cik")["acquirer"].agg(lambda s: "; ".join(sorted(set(s.dropna())))[:80]))
    smp = tgt.sample(N_SAMPLE, random_state=config.RANDOM_STATE).sort_values("event_date")
    smp["acquirer_from_filings"] = smp["cik"].map(a).fillna("")
    if VERDICTS.exists():
        v = pd.read_csv(VERDICTS)[["cik", "manual_verdict", "takeover"]]
        smp = smp.merge(v, on="cik", how="left")
        print("\nManual review of the audit sample:\n"
              + smp["manual_verdict"].value_counts().to_string()
              + f"\nprecision (change of control as defined): {smp['takeover'].mean():.0%}")
    else:
        smp["manual_verdict"] = ""
    cols = ["cik", "name", "event_date", "forms", "last_periodic", "evidence",
            "acquirer_from_filings", "manual_verdict"]
    smp[cols].to_csv(T / "label_audit_sample.csv", index=False)
    print(f"\nAudit sample ({N_SAMPLE}):\n" + smp[cols[:7]].to_string(index=False))

    # ---- known deals
    norm = comp.assign(n=comp["name"].fillna("").str.upper().str.replace(r"[^A-Z0-9 ]", "", regex=True))
    out = []
    for name, year, expect in KNOWN_DEALS:
        ciks = norm.loc[norm["n"].str.startswith(name.replace("-", "")), "cik"]
        e = events[events["cik"].isin(ciks) & events["event_date"].dt.year.between(year - 1, year + 1)]
        got = bool(e["completed"].any())
        out.append({"company": name, "year": year, "expected_completed": expect,
                    "matched_firm": "; ".join(comp.loc[comp["cik"].isin(e["cik"]), "name"].unique()),
                    "deal_filing_found": len(e) > 0, "label_completed": got,
                    "correct": got == expect})
    kd = pd.DataFrame(out)
    kd.to_csv(T / "label_known_deals.csv", index=False)
    print("\nKnown deals:\n" + kd.to_string(index=False))
    for flag, lab in ((True, "recall on completed deals"), (False, "specificity on failed deals")):
        s = kd[kd["expected_completed"] == flag]
        print(f"{lab}: {s['correct'].sum()}/{len(s)}")
    return {"corroboration": summary, "sample": smp, "known_deals": kd}


def _history_from(z: zipfile.ZipFile, names: list[str]) -> pd.DataFrame:
    frames = []
    for n in names:
        d = json.loads(z.read(n))
        f = d.get("filings", {}).get("recent", d)
        if "form" not in f:
            continue
        frames.append(pd.DataFrame({"form": f["form"], "date": f["filingDate"],
                                    "items": f.get("items", [""] * len(f["form"]))}))
    if not frames:
        return pd.DataFrame({"form": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                             "items": pd.Series(dtype=str)})
    h = pd.concat(frames, ignore_index=True)
    h["date"] = pd.to_datetime(h["date"])
    h["items"] = h["items"].fillna("").astype(str)
    return h


if __name__ == "__main__":
    run()
