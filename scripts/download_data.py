"""Fetch the Kaggle 'Marketing A/B Testing' dataset into data/raw/marketing_AB.csv.

Tries kagglehub (requires a Kaggle API token at ~/.kaggle/kaggle.json or
KAGGLE_USERNAME/KAGGLE_KEY env vars). Falls back to printing manual
download instructions if kagglehub is unavailable or unauthenticated.
"""

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "data" / "raw" / "marketing_AB.csv"
KAGGLE_SLUG = "faviovaz/marketing-ab-testing"

MANUAL_INSTRUCTIONS = f"""
Could not auto-download the dataset. Please download it manually:

  1. Visit https://www.kaggle.com/datasets/{KAGGLE_SLUG}
  2. Download the CSV (marketing_AB.csv)
  3. Place it at: {DEST}

Or, with the Kaggle CLI configured (~/.kaggle/kaggle.json):

  kaggle datasets download -d {KAGGLE_SLUG} -p {DEST.parent} --unzip
"""


def main() -> int:
    try:
        import kagglehub
    except ImportError:
        print("kagglehub not installed.")
        print(MANUAL_INSTRUCTIONS)
        return 1

    try:
        path = kagglehub.dataset_download(KAGGLE_SLUG)
    except Exception as e:  # noqa: BLE001 -- fall back to manual instructions on any failure
        print(f"kagglehub download failed: {e}")
        print(MANUAL_INSTRUCTIONS)
        return 1

    src_dir = Path(path)
    csv_files = list(src_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV found in downloaded dataset at {src_dir}")
        print(MANUAL_INSTRUCTIONS)
        return 1

    DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_files[0], DEST)
    print(f"Saved dataset to {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
