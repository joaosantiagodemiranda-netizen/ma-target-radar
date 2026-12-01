"""Step 7 - Firm-year panel with point-in-time features and the takeover label.

One observation = one 10-K filed in OBS_FIRST_YEAR..OBS_LAST_YEAR. The prediction
date t is the 10-K filing date. Every feature uses only information public at t:

  Fundamentals   values reported inside that 10-K (see xbrl.py)
  SIC activity   share of same-SIC3 peers with a deal filing in the 24m before t
  Text activity  same, but peers = 50 nearest neighbours by TF-IDF / embeddings
  Text peers     nearest neighbours of the firm's report among all reports of the
                 PREVIOUS fiscal year (every one filed before t)
  Target-like    similarity to firms that were *verifiably* acquired before t
                 (event + 18m completion window < 1 Jan of the filing year)
  Fluidity       1 - cos(own description at t, own description one year earlier)
  Signals        counts of 'strategic alternatives', activist, going-concern... text

Label  y = 1 if a completed-takeover event occurs in (t + GUARD_DAYS, t + 365d].
Dropped: deal filings within GUARD_DAYS of t (deal likely already announced) and
10-Ks whose own text discloses a signed merger agreement (pending_deal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

FUND_FEATURES = [
    "log_assets", "log_float", "roa", "op_margin", "loss", "sales_growth", "asset_growth",
    "leverage", "debt_assets", "cash_assets", "current_ratio", "cfo_assets", "capex_assets",
    "rnd_assets", "goodwill_assets", "div_payer", "mtb", "grd",
]
SIC_FEATURES = ["sic_deal_activity", "sic_n_peers", "own_prior_deal"]
SIGNAL_FEATURES = ["sig_strategic_alt", "sig_activist", "sig_going_concern",
                   "sig_change_control", "sig_consolidation"]
TFIDF_FEATURES = ["tfidf_deal_activity", "tfidf_deal_activity_w", "tfidf_crowd"]
EMB_FEATURES = ["emb_deal_activity", "emb_deal_activity_w", "emb_crowd",
                "emb_target_like", "emb_fluidity"]
WINDOW = 730  # deal-activity look-back (days)


# ----------------------------------------------------------------------------- helpers
def _safe_div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    out[~np.isfinite(out)] = np.nan
    return out


def observations(filings: pd.DataFrame) -> pd.DataFrame:
    ann = filings[filings["form"].isin(config.ANNUAL_FORMS)].copy()
    ann["fyear"] = ann["date"].dt.year
    ann = ann[ann["fyear"].between(config.OBS_FIRST_YEAR, config.OBS_LAST_YEAR)]
    ann = ann.sort_values("date").drop_duplicates(["cik", "fyear"])
    return ann[["cik", "fyear", "date", "accession"]].reset_index(drop=True)


def fiscal_year(fy_end: pd.Series) -> pd.Series:
    """Fiscal year of a 10-K = year of its period end. 52/53-week years that end in the
    first days of January belong to the previous fiscal year."""
    fy = fy_end.dt.year
    early_jan = (fy_end.dt.month == 1) & (fy_end.dt.day <= 7)
    return (fy - early_jan.astype(int)).astype("Int64")


def attach_docs(obs: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    """Match each 10-K to its Item 1 text.

    EDGAR-CORPUS files carry no accession number and its `year` is the FISCAL year
    of the report (e.g. FY2015 10-K filed in March 2016 -> year 2015). Matching on
    the *filing* year would pair a 10-K with the NEXT year's report: future text
    (look-ahead) for surviving firms, and no text at all for a target's final 10-K
    (selection bias against targets). We therefore match on (cik, fiscal year of
    the 10-K's XBRL period end). Retail calendars ending Jan-Mar may be indexed one
    year earlier in the corpus; that is tried only when the primary key fails.
    """
    docs = docs.reset_index(drop=True).assign(doc_row=lambda d: np.arange(len(d)))
    keep = ["doc_row", "n_words", "pending_deal"] + [c for c in docs if c.startswith("sig_")]
    d2 = docs.drop_duplicates(["cik", "year"])[["cik", "year"] + keep]
    obs = obs.copy()
    obs["doc_year"] = fiscal_year(obs["fy_end"])
    out = obs.merge(d2.rename(columns={"year": "doc_year"}), on=["cik", "doc_year"], how="left")
    miss = out["doc_row"].isna() & (obs["fy_end"].dt.month <= 3).to_numpy()
    if miss.any():
        alt = out.loc[miss, ["cik", "doc_year"]].assign(doc_year=lambda d: d["doc_year"] - 1)
        fb = alt.merge(d2.rename(columns={"year": "doc_year"}), on=["cik", "doc_year"], how="left")
        out.loc[miss, keep] = fb[keep].to_numpy()
        hit = fb["doc_row"].notna().to_numpy()          # aligned with the `miss` rows only
        out.loc[out.index[miss][hit], "doc_year"] = alt["doc_year"].to_numpy()[hit]
    # one document can belong to one 10-K only
    dup = out["doc_row"].notna() & out.duplicated("doc_row", keep="first")
    out.loc[dup, "doc_row"] = np.nan
    out["doc_row"] = out["doc_row"].astype("Int64")
    return out


def attach_fundamentals(obs: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    fund = fund.drop(columns=["cik", "filed"], errors="ignore")
    return obs.merge(fund, on="accession", how="left")


def clean_public_float(p: pd.DataFrame) -> pd.DataFrame:
    """dei:EntityPublicFloat on the 10-K cover is often tagged with the wrong scale
    (e.g. Albemarle FY2012: 1e18; Qualcomm FY2011: 8.7e16; GE FY2012: 2.0e8). Values
    above $3tn or outside [0.001x, 100x] total assets are treated as missing."""
    pf, A = p["public_float"], p["assets_cur"]
    ratio = pf / A.where(A > 0)
    bad = (pf > 0) & ((pf > config.FLOAT_MAX_USD) |
                      ~ratio.between(*config.FLOAT_ASSET_RATIO_BOUNDS))
    print(f"  public_float: {int(bad.sum())} implausible values set to missing (XBRL scale errors)")
    p.loc[bad, "public_float"] = np.nan
    return p


def fundamental_features(p: pd.DataFrame) -> pd.DataFrame:
    p = clean_public_float(p)
    A = p["assets_cur"]
    p["log_assets"] = np.log(A.where(A > 0))
    p["log_float"] = np.log(p["public_float"].where(p["public_float"] > 0))
    p["roa"] = _safe_div(p["net_income_cur"], A)
    p["op_margin"] = _safe_div(p["op_income_cur"], p["revenue_cur"])
    p["loss"] = (p["net_income_cur"] < 0).astype(float).where(p["net_income_cur"].notna())
    p["sales_growth"] = _safe_div(p["revenue_cur"], p["revenue_prev"]) - 1
    p["asset_growth"] = _safe_div(A, p["assets_prev"]) - 1
    p["leverage"] = _safe_div(p["liabilities_cur"], A)
    p["debt_assets"] = _safe_div(p["lt_debt_cur"].fillna(0), A)
    p["cash_assets"] = _safe_div(p["cash_cur"], A)
    p["current_ratio"] = _safe_div(p["cur_assets_cur"], p["cur_liab_cur"])
    p["cfo_assets"] = _safe_div(p["cfo_cur"], A)
    p["capex_assets"] = _safe_div(p["capex_cur"].fillna(0), A)
    p["rnd_assets"] = _safe_div(p["rnd_cur"].fillna(0), A)
    p["goodwill_assets"] = _safe_div(p["goodwill_cur"].fillna(0), A)
    p["div_payer"] = (p["dividends_cur"].fillna(0) > 0).astype(float)
    p["mtb"] = _safe_div(p["public_float"], p["equity_cur"].where(p["equity_cur"] > 0))
    # Palepu (1986) growth-resource imbalance, cut-offs = medians of the *previous* year
    med = (p.groupby("fyear")[["sales_growth", "cash_assets", "leverage"]].median()
           .shift(1).reindex(p["fyear"]).to_numpy())
    g, liq, lev = (p[["sales_growth", "cash_assets", "leverage"]].to_numpy().T)
    p["grd"] = (((g < med[:, 0]) & (liq > med[:, 1]) & (lev < med[:, 2])) |
                ((g > med[:, 0]) & (liq < med[:, 1]) & (lev > med[:, 2]))).astype(float)
    return p


def label(p: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    def next_event(ev):
        e = ev[["cik", "event_date"]].sort_values("event_date")
        m = pd.merge_asof(p[["cik", "date"]].reset_index().sort_values("date"), e,
                          left_on="date", right_on="event_date", by="cik",
                          direction="forward", allow_exact_matches=True)
        return m.set_index("index").sort_index()["event_date"]
    done = next_event(events[events["completed"]])
    anyev = next_event(events)
    d_done = (done - p["date"]).dt.days
    d_any = (anyev - p["date"]).dt.days
    p["days_to_event"] = d_done
    p["y"] = (d_done > config.GUARD_DAYS) & (d_done <= config.GUARD_DAYS + config.LABEL_HORIZON_DAYS)
    p["y"] = p["y"].astype(int)
    p["guard_drop"] = d_any.between(0, config.GUARD_DAYS)
    return p


def deal_activity(pairs: pd.DataFrame, ev_dates: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """pairs: obs_id, date, nbr_cik, sim -> share of neighbours with a deal in [t-730, t)."""
    m = pairs.merge(ev_dates.rename(columns={"cik": "nbr_cik"}), on="nbr_cik", how="left")
    m["hit"] = ((m["event_date"] < m["date"]) &
                (m["event_date"] >= m["date"] - pd.Timedelta(days=WINDOW))).astype(float)
    per_pair = m.groupby(["obs_id", "nbr_cik"], sort=False).agg(hit=("hit", "max"), sim=("sim", "first"))
    per_pair["w"] = per_pair["hit"] * per_pair["sim"].clip(lower=0)
    g = per_pair.groupby(level=0)
    out = pd.DataFrame({
        f"{prefix}_deal_activity": g["hit"].mean(),
        f"{prefix}_deal_activity_w": g["w"].sum() / g["sim"].apply(lambda s: s.clip(lower=0).sum()).clip(lower=1e-9),
    })
    return out


def sic_features(p: pd.DataFrame, ev_dates: pd.DataFrame) -> pd.DataFrame:
    base = p[["obs_id", "cik", "fyear", "date", "sic3"]]
    pairs = base.merge(base[["fyear", "sic3", "cik"]].rename(columns={"cik": "nbr_cik"}),
                       on=["fyear", "sic3"])
    pairs = pairs[pairs["cik"] != pairs["nbr_cik"]].assign(sim=1.0)
    act = deal_activity(pairs[["obs_id", "date", "nbr_cik", "sim"]], ev_dates, "sic")
    act["sic_n_peers"] = pairs.groupby("obs_id").size()
    own = base.merge(ev_dates, on="cik", how="left")
    own["hit"] = ((own["event_date"] < own["date"]) &
                  (own["event_date"] >= own["date"] - pd.Timedelta(days=WINDOW)))
    act["own_prior_deal"] = own.groupby("obs_id")["hit"].max().astype(float)
    return act[["sic_deal_activity", "sic_n_peers", "own_prior_deal"]]


def tfidf_features(p, nb, ev_dates):
    # neighbours of the firm's previous fiscal-year report: every document in that
    # cross-section was filed before t, so the peer set is strictly point-in-time
    q = p[["obs_id", "cik", "doc_year", "date"]].assign(year=lambda d: d["doc_year"] - 1)
    pairs = q.merge(nb, on=["cik", "year"])
    act = deal_activity(pairs[["obs_id", "date", "nbr_cik", "sim"]], ev_dates, "tfidf")
    act["tfidf_crowd"] = pairs.sort_values("sim", ascending=False).groupby("obs_id")["sim"].apply(
        lambda s: s.head(10).mean())
    return act


def emb_features(p, docs, E, events, ev_dates, k=config.N_NEIGHBORS):
    E = E.astype(np.float32)
    docs = docs.reset_index(drop=True)
    has = p["doc_row"].notna()
    frames = []
    # (a) nearest neighbours among all 10-Ks of the PREVIOUS fiscal year (filed before t)
    for y, g in p[has].groupby("doc_year"):
        pool = np.where(docs["year"].to_numpy() == int(y) - 1)[0]
        kk = min(k, len(pool) - 1)
        if kk < 1:      # no previous-year corpus (e.g. FY2009 docs: corpus starts in 2009)
            continue    # -> emb neighbour features stay NaN, as tfidf_features already does
        S = E[g["doc_row"].astype(int).to_numpy()] @ E[pool].T
        own = docs["cik"].to_numpy()[pool]
        S[own[None, :] == g["cik"].to_numpy()[:, None]] = -1          # exclude self
        top = np.argpartition(-S, kk, axis=1)[:, :kk]
        sims = np.take_along_axis(S, top, axis=1)
        frames.append(pd.DataFrame({
            "obs_id": np.repeat(g["obs_id"].to_numpy(), kk),
            "date": np.repeat(g["date"].to_numpy(), kk),
            "nbr_cik": own[top].ravel(), "sim": sims.ravel()}))
    pairs = pd.concat(frames, ignore_index=True)
    act = deal_activity(pairs, ev_dates, "emb")
    act["emb_crowd"] = pairs.sort_values("sim", ascending=False).groupby("obs_id")["sim"].apply(
        lambda s: s.head(10).mean())

    # (b) similarity to verifiably-completed past targets (their last pre-deal 10-K)
    done = events[events["completed"]][["cik", "event_date"]]
    d = docs[["cik", "year"]].assign(doc_row=np.arange(len(docs)))
    t = done.merge(d, on="cik")
    t = t[t["year"] < t["event_date"].dt.year].sort_values("year").drop_duplicates("cik", keep="last")
    tl = {}
    for y, g in p[has].groupby("fyear"):
        cutoff = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=config.DELIST_WINDOW_DAYS)
        tt = t[t["event_date"] < cutoff]
        if len(tt) < 5:
            continue
        S = E[g["doc_row"].astype(int).to_numpy()] @ E[tt["doc_row"].to_numpy()].T
        S[tt["cik"].to_numpy()[None, :] == g["cik"].to_numpy()[:, None]] = -1
        top5 = -np.sort(-S, axis=1)[:, :5].mean(axis=1)
        tl.update(dict(zip(g["obs_id"], top5)))
    act["emb_target_like"] = pd.Series(tl)

    # (c) fluidity: change of own description vs previous year
    prev = d.assign(year=d["year"] + 1).drop_duplicates(["cik", "year"]).rename(
        columns={"doc_row": "prev_row", "year": "doc_year"})
    q = p[has][["obs_id", "cik", "doc_year", "doc_row"]].merge(prev, on=["cik", "doc_year"])
    flu = 1 - np.einsum("ij,ij->i", E[q["doc_row"].astype(int)], E[q["prev_row"]])
    act["emb_fluidity"] = pd.Series(flu, index=q["obs_id"].to_numpy())
    return act


# ----------------------------------------------------------------------------- build
def build(save: bool = True) -> pd.DataFrame:
    P = config.PROCESSED
    filings = pd.read_parquet(P / "filings.parquet")
    events = pd.read_parquet(P / "events.parquet")
    fund = pd.read_parquet(P / "fundamentals.parquet")
    comp = pd.read_parquet(P / "companies.parquet")
    docs = pd.read_parquet(P / "doc_index.parquet")
    nb = pd.read_parquet(P / "tfidf_neighbors.parquet")
    E = np.load(P / "embeddings.npy")

    attrition = []

    def log(step, df):
        attrition.append((step, len(df), int(df["y"].sum()), round(df["y"].mean(), 4)))

    p = observations(filings).reset_index(drop=True)
    p = label(p, events)                      # label first, so attrition shows lost targets
    log("10-K filings 2010-2020", p)
    p = p.merge(comp[["cik", "name", "sic"]], on="cik", how="left")
    excl = np.zeros(len(p), bool)
    for lo, hi in config.EXCLUDED_SIC_RANGES:
        excl |= p["sic"].between(lo, hi).to_numpy()
    p = p[~excl & p["sic"].notna()]; log("excl. financials / missing SIC", p)
    p = attach_fundamentals(p, fund)
    p = p[p["assets_cur"] >= config.MIN_ASSETS_USD]; log("XBRL match, assets >= $10m", p)
    p = attach_docs(p, docs)
    p = p[p["doc_row"].notna()]; log("10-K text matched (fiscal year)", p)
    p = p[~p["guard_drop"]]; log("excl. deal filing < 90d after 10-K", p)
    p = p[~p["pending_deal"].astype(bool)]; log("excl. 10-K discloses signed deal", p)
    p = p.reset_index(drop=True)
    p["obs_id"] = np.arange(len(p))
    p["sic3"] = (p["sic"] // 10).astype(int)

    p = fundamental_features(p)
    ev_dates = events[["cik", "event_date"]]
    p = p.join(sic_features(p, ev_dates), on="obs_id")
    p = p.join(tfidf_features(p, nb, ev_dates), on="obs_id")
    p = p.join(emb_features(p, docs, E, events, ev_dates), on="obs_id")

    att = pd.DataFrame(attrition, columns=["step", "obs", "targets", "target_rate"])
    print(att.to_string(index=False))
    print(p.groupby("fyear")["y"].agg(["size", "sum", "mean"]).to_string())
    if save:
        p.to_parquet(P / "panel.parquet", index=False)
        att.to_csv(config.TABLES / "sample_attrition.csv", index=False)
    return p


if __name__ == "__main__":
    build()
