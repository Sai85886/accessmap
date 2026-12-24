"""One-command end-to-end runner for the AccessMap analytical pipeline.

Usage:
    python -m scripts.run_pipeline
    python -m scripts.run_pipeline --skip-fetch   # reuse cached raw data
"""

from __future__ import annotations

import argparse

from src.evaluate.experiments import run_all_experiments
from src.ingest.clean_data import run_cleaning
from src.ingest.fetch_data import fetch_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AccessMap E2E pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip raw data download.")
    parser.add_argument("--force-fetch", action="store_true", help="Force re-download raw data.")
    args = parser.parse_args()

    if not args.skip_fetch:
        print("=== Step 1/3: Fetching public datasets ===")
        fetch_all(config_path=args.config, force=args.force_fetch)
    else:
        print("=== Step 1/3: Skipping fetch (using cached data/raw/) ===")

    print("=== Step 2/3: Cleaning, joining, and validating datasets ===")
    run_cleaning(config_path=args.config)

    print("=== Step 3/3: Running baseline, optimization, and sensitivity experiments ===")
    run_all_experiments(config_path=args.config)
    print("=== Pipeline complete! Launch dashboard with: streamlit run app/streamlit_app.py ===")


if __name__ == "__main__":
    main()
