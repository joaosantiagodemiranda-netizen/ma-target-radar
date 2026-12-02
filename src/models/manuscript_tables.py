"""Step 11 - Tables that appear only in the manuscript (Sections 4.2 and 4.5).

Everything else in the paper comes straight from evaluate.py / figures.py. This step
reshapes those outputs into the exact tables printed in the manuscript:

  robustness_text_gain.csv  Section 4.2  AP of M3 vs M5 by cut, text gain, M5 AUC
  shap_importance.csv       Section 4.5  mean |SHAP| of M5 (last test year), top 15,
                                         with the Spearman sign of SHAP vs feature value
  worked_examples.csv       Section 4.5  probability, rank and top-6 SHAP drivers of the
                                         named example firms (and of every top-50 hit
                                         in the last test year)

    python -m src.models.manuscript_tables
"""
from __future__ import annotations

import pandas as pd

from src import config

MAIN, BASE = "M5_gbm_emb", "M3_gbm_sic"
EXAMPLES = ("NUANCE COMMUNICATIONS", "LEAF GROUP")   # name prefixes, Section 4.5
TOP_K, N_DRIVERS = 50, 6


def robustness_text_gain(rb: pd.DataFrame) -> pd.DataFrame:
    w = rb.pivot_table(index="cut", columns="model", values=["ap", "auc", "targets"])
    out = pd.DataFrame({
        "targets": w[("targets", MAIN)].astype(int),
        "ap_M3": w[("ap", BASE)], "ap_M5": w[("ap", MAIN)],
        "auc_M5": w[("auc", MAIN)],
    })
    out["text_gain"] = out["ap_M5"] - out["ap_M3"]
    order = ["Full sample", "2014-2016", "2017-2020", "Excl. going-private",
             "Small firms", "Mid firms", "Large firms"]
    return out.reindex([c for c in order if c in out.index]).round(3)


def shap_importance(sv: pd.DataFrame, X: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    s = sv.drop(columns="obs_id")
    imp = s.abs().mean().sort_values(ascending=False).head(top)
    sign = {c: s[c].reset_index(drop=True).corr(X[c].reset_index(drop=True), method="spearman")
            for c in imp.index}
    return pd.DataFrame({"mean_abs_shap": imp.round(4),
                         "spearman_shap_vs_value": pd.Series(sign).round(2)})


def worked_examples(pred, panel, sv, X) -> pd.DataFrame:
    year = int(pred["fyear"].max())
    m = (pred[(pred.model == MAIN) & (pred.fyear == year)]
         .merge(panel[["obs_id", "name", "date"]], on="obs_id"))
    m["rank"] = m["p"].rank(ascending=False, method="first").astype(int)
    base_rate = m["y"].mean()
    names = m["name"].fillna("").str.upper()
    pick = m[names.str.startswith(EXAMPLES) | ((m["rank"] <= TOP_K) & (m["y"] == 1))]
    s = sv.drop(columns="obs_id").set_index(sv["obs_id"])
    x = X.set_index(sv["obs_id"])
    rows = []
    for r in pick.sort_values("rank").itertuples():
        if r.obs_id not in s.index:
            continue
        top = s.loc[r.obs_id].abs().sort_values(ascending=False).index[:N_DRIVERS]
        for k, f in enumerate(top, 1):
            rows.append({"name": r.name, "10k_date": r.date.date(), "test_year": year,
                         "p": round(r.p, 4), "p_vs_base_rate": round(r.p / base_rate, 2),
                         "rank": r.rank, "of_firms": len(m), "acquired_label": r.y,
                         "driver_rank": k, "feature": f,
                         "value": round(float(x.loc[r.obs_id, f]), 3),
                         "shap": round(float(s.loc[r.obs_id, f]), 3)})
    return pd.DataFrame(rows)


def run() -> dict[str, pd.DataFrame]:
    P, T = config.PROCESSED, config.TABLES
    out = {"robustness_text_gain": robustness_text_gain(pd.read_csv(T / "robustness.csv"))}
    shap_path = P / f"shap_{MAIN}.parquet"
    if shap_path.exists():
        sv = pd.read_parquet(shap_path)
        X = pd.read_parquet(P / f"shap_X_{MAIN}.parquet")
        out["shap_importance"] = shap_importance(sv, X)
        out["worked_examples"] = worked_examples(
            pd.read_parquet(P / "oos_predictions.parquet"),
            pd.read_parquet(P / "panel.parquet", columns=["obs_id", "name", "date"]), sv, X)
    for name, df in out.items():
        df.to_csv(T / f"{name}.csv", index=name != "worked_examples")
        print(f"\n--- {name} ---\n{df.head(20).to_string()}")
    return out


if __name__ == "__main__":
    run()
