"""Run the modelling stage (Steps 7-11) on data/processed/ and regenerate every
table and figure used in the manuscript. If data/raw/submissions.zip is present
(downloaded by run_data.py), the label validation of Section 3.3 is re-run too.

    python run_models.py
"""
import time

from src.features import panel
from src import config
from src.data import label_audit
from src.models import evaluate, figures, manuscript_tables, train

if __name__ == "__main__":
    t = time.time()
    print("=== Step 7: firm-year panel ===");          panel.build()
    print("\n=== Step 8: model ladder (expanding window) ==="); train.run()
    print("\n=== Step 9: evaluation ===");             evaluate.run()
    print("\n=== Step 10: figures ===");               figures.run()
    print("\n=== Step 11: manuscript tables ===");     manuscript_tables.run()
    if (config.RAW / "submissions.zip").exists():
        print("\n=== Label validation (Section 3.3) ==="); label_audit.run()
    print(f"\nDone in {time.time() - t:.0f}s. Tables: reports/tables/  Figures: reports/figures/")
