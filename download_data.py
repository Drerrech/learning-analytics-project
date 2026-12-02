"""Download the OULAD dataset from Kaggle into data/.

Usage:
    python download_data.py

The dataset is public, so the script first tries Kaggle's download endpoint
without credentials. If that fails, download the zip manually from
https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad
and either unzip it into data/ or run:
    python download_data.py --zip path/to/archive.zip
"""

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET = "anlgrbz/student-demographics-online-education-dataoulad"
URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"
DATA_DIR = Path(__file__).resolve().parent / "data"

EXPECTED_FILES = [
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
]


def missing_files(data_dir: Path) -> list[str]:
    return [name for name in EXPECTED_FILES if not (data_dir / name).exists()]


def download(url: str, dest: Path, max_attempts: int = 5) -> None:
    """Download url to dest, resuming with HTTP Range requests if the
    connection ends before Content-Length bytes have arrived."""
    print(f"Downloading {url}")
    headers = {"User-Agent": "oulad-downloader"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as resp:
        final_url = resp.geturl()  # signed storage URL after Kaggle's redirect
        total = int(resp.headers["Content-Length"])
        with open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)

    for _ in range(max_attempts):
        size = dest.stat().st_size
        if size >= total:
            break
        print(f"  got {size}/{total} bytes, resuming")
        request = urllib.request.Request(
            final_url, headers={**headers, "Range": f"bytes={size}-"}
        )
        with urllib.request.urlopen(request) as resp, open(dest, "ab") as out:
            shutil.copyfileobj(resp, out)

    size = dest.stat().st_size
    if size != total:
        raise OSError(f"incomplete download: {size}/{total} bytes")
    print(f"Saved {dest} ({size / 1e6:.1f} MB)")


def extract(zip_path: Path, data_dir: Path) -> None:
    """Extract the CSV files, flattening any folders inside the archive."""
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if name in EXPECTED_FILES:
                with archive.open(member) as src, open(data_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, help="use an already downloaded zip")
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    if not args.force and not missing_files(DATA_DIR):
        print(f"All files already present in {DATA_DIR}")
        return 0

    zip_path = args.zip
    if zip_path is None:
        zip_path = DATA_DIR / "oulad.zip"
        try:
            download(URL, zip_path)
        except Exception as exc:  # network errors, HTTP 401/403, ...
            print(f"Download failed: {exc}")
            print(__doc__)
            return 1

    extract(zip_path, DATA_DIR)
    missing = missing_files(DATA_DIR)
    if missing:
        print(f"Missing after extraction: {missing}")
        return 1
    print(f"Dataset ready in {DATA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
