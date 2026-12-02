# M&A Target Radar

**Does text-based product-market similarity improve the prediction of takeover targets?**
Capstone project, *AI for Finance* (Prof. Josep Gisbert), IE University, 2026. Author: João Santiago de Miranda.

An M&A advisory team can only cover a limited number of companies actively. This
project ranks every US-listed non-financial company by its probability of becoming
a completed takeover target within 12 months of its 10-K. It then measures the
economic value of that ranking as *coverage economics*: the targets, deal value
and sell-side fee pool captured by a top-K coverage list, compared with
practitioner rules of thumb.

## Approach

| Rung | Model | Information set |
|---|---|---|
| M0 | Base rate | none (naive) |
| M1 | Logistic regression | Palepu (1986) fundamentals |
| M2 | LightGBM | 18 point-in-time fundamentals |
| M3 | LightGBM | + SIC-industry deal activity (merger waves) |
| M4 | LightGBM | + TF-IDF product-market peers (Hoberg & Phillips-style) + text signals |
| M5 | LightGBM | + multilingual transformer embeddings of the 10-K business description |
| M6 | Logistic regression | all M5 features (separates feature value from model non-linearity) |
| M7 | Ensemble | equal-weight average of M5 and M6 probabilities |

Economic evaluation adds two practitioner baselines (largest firms first, hottest
SIC industry), a random list, and a fee-weighted ranking (P(target) x expected fee).

All data is free and public: SEC EDGAR index, XBRL company facts, SEC
submissions, and EDGAR-CORPUS for 10-K text. There is no WRDS, CRSP or SDC
dependency.

### Guarding against leakage and look-ahead bias
- **Point-in-time fundamentals.** Values come from the 10-K's own XBRL accession, never from later restatements.
- **Purged expanding-window validation.** A training observation is used only if its full label window closed before the test year starts.
- **Tuning inside the training window.** Hyperparameters are tuned on the last fully resolved training year.
- **Deals already in play are removed.** Observations are dropped if a deal filing comes within 90 days of the 10-K, or if the 10-K text discloses a signed merger agreement. This rule is applied regardless of outcome.
- **Neighbourhood features look backward only.** Deal-activity features count filings strictly before the prediction date. The target-likeness feature uses only deals whose completion was observable before the test year.
- **Text matched by fiscal year.** EDGAR-CORPUS indexes reports by *fiscal* year and has no accession numbers, so each 10-K is matched to the text of its own fiscal year (from its XBRL period end). Matching on filing year would attach the *next* year's report: future text for survivors, and missing text for targets' final 10-Ks.
- **Text peer sets use the previous fiscal year.** Every peer report was already filed at the prediction date.
- **In-fold preprocessing.** Winsorisation bounds and embedding PCA are fitted on training folds only.

### Data cleaning
- **Missing values.** Median imputation with missing-value indicators (fitted in-fold).
- **XBRL public float.** Cover-page float is often tagged at the wrong scale (e.g. 1e18).
  Values above $3tn or outside 0.001x-100x total assets are set to missing
  (`panel.clean_public_float`, bounds in `config.py`).

### Label without SDC
A firm counts as a **completed target** if it is named in a merger proxy,
information statement, tender-offer filing or 13E-3 schedule, *and* it stops
filing 10-Ks/10-Qs within 18 months. This separates targets from acquirers
(which keep filing) and from failed deals. See `src/data/labels.py`.

## Reproduce

```bash
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your@email.com"   # required by SEC

python run_data.py      # steps 1-6, ~2 h, GPU recommended (or notebooks/01_data_pipeline.ipynb on Colab)
python run_models.py    # steps 7-11 + label validation, ~12 min on CPU, regenerates every table and figure
pytest -q               # unit tests + end-to-end test on synthetic data
```

Outputs go to `$MTR_ROOT` (default: the repo folder): `data/processed/`,
`reports/tables/*.csv` and `reports/figures/*.png`. Every number in the manuscript
comes from these files:

| Manuscript | File (`reports/tables/` unless noted) | Produced by |
|---|---|---|
| 3.3 Label validation | `label_corroboration.csv`, `label_audit_sample.csv`, `label_known_deals.csv`; manual verdicts in `validation/label_audit_verdicts.csv` | `src/data/label_audit.py` |
| 3.4 Sample construction | `sample_attrition.csv` | `src/features/panel.py` |
| 4.1 Model ladder, bootstrap | `summary.csv`, `bootstrap.csv` | `src/models/evaluate.py` |
| 4.2 Robustness | `robustness_text_gain.csv` (from `robustness.csv`) | `src/models/manuscript_tables.py` |
| 4.3 Coverage economics | `coverage_k50.csv` | `src/models/evaluate.py` |
| 4.4 Error analysis | `error_analysis_k50.csv` | `src/models/evaluate.py` |
| 4.5 SHAP, worked example | `shap_importance.csv`, `worked_examples.csv` | `src/models/manuscript_tables.py` |
| Figures | `reports/figures/*.png` | `src/models/figures.py` |

**On Google Colab** (how the reported results were produced):
1. Open `notebooks/01_data_pipeline.ipynb` from GitHub in Colab. It mounts Google
   Drive and sets `MTR_ROOT=/content/drive/MyDrive/ma-target-radar`, so a disconnect
   never loses finished steps (each step is cached; re-run the cell to resume).
2. Step 6 embeds `MTR_EMBED_MAX_CHUNKS` chunks of 120 words per 10-K (default **1**:
   the opening of Item 1, ~3 h on CPU, checkpointed per year). Set it to 10 on a GPU
   for the fuller representation.
3. For the models, in a new cell:
   `!MTR_ROOT=/content/drive/MyDrive/ma-target-radar python run_models.py`

Peer and buyer engine (Portuguese or English input):
```bash
python -m src.app.peer_engine "Companhia de concessões rodoviárias em São Paulo..." --size 1.5e9
```

## Repository map

```
src/config.py            every design parameter (sample, label rules, filters)
src/data/                1 index · 2 labels · 3 XBRL · 4 metadata · 5 10-K text
src/features/embed.py    6 TF-IDF neighbours + transformer embeddings
src/features/panel.py    7 firm-year panel, point-in-time features, label
src/models/cv.py         purged expanding-window splits
src/models/train.py      8 model ladder + tuning + SHAP
src/models/evaluate.py   9 statistical + economic evaluation, error analysis, robustness
src/models/figures.py    10 manuscript figures
src/models/manuscript_tables.py  11 tables printed only in the manuscript (robustness, SHAP, worked example)
src/data/label_audit.py  label validation: SEC corroboration, audit sample, known deals
validation/              manual verdicts for the 50-event label audit
src/app/peer_engine.py   peer / strategic-buyer search
tests/                   unit tests, synthetic data generator, end-to-end test
```

## Data sources
- SEC EDGAR full-index: https://www.sec.gov/Archives/edgar/full-index/
- SEC XBRL company facts and submissions (bulk): https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- EDGAR-CORPUS, Loukas et al. (2021): https://huggingface.co/datasets/eloukas/edgar-corpus
- Embedding model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

## Use of generative AI
Claude (Anthropic) was used to help write and test the code and to draft
documentation. All design choices, results and interpretation were reviewed and
are the author's responsibility.
