#!/usr/bin/env python3
"""Download the AWS Open Data humor-detection CSVs into <project>/data.

The training scripts expect these files and will not fetch them themselves:

    data/Humorous.csv
    data/Non-humorous-unbiased.csv
    data/Non-humorous-biased.csv

The biased file is published on S3 under the misspelled key
"Non-humours-biased.csv". It is saved locally with the spelling the
training code looks for.

Usage (from anywhere):

    python src/download_data.py
    python src/download_data.py --force
"""

import argparse
import os
import sys
import urllib.request

# Public AWS Open Data bucket used by the original humor-detection release.
URLS = {
    "Humorous.csv": "https://humor-detection-pds.s3-us-west-2.amazonaws.com/Humorous.csv",
    "Non-humorous-unbiased.csv": "https://humor-detection-pds.s3-us-west-2.amazonaws.com/Non-humorous-unbiased.csv",
    # S3 object key keeps the original "humours" typo; local name does not.
    "Non-humorous-biased.csv": "https://humor-detection-pds.s3-us-west-2.amazonaws.com/Non-humours-biased.csv",
    "README.txt": "https://humor-detection-pds.s3-us-west-2.amazonaws.com/README.txt",
}

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(PROJECT_DIR, "data")


def download(url, dest_path):
    tmp_path = dest_path + ".part"
    try:
        urllib.request.urlretrieve(url, tmp_path)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def main():
    parser = argparse.ArgumentParser(description="Download humor-detection CSVs into data/.")
    parser.add_argument(
        "--dest",
        default=DEFAULT_DEST,
        help=f"Directory to save files (default: {DEFAULT_DEST})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=True)
    print(f"Saving datasets to: {args.dest}")

    failed = []
    for filename, url in URLS.items():
        dest_path = os.path.join(args.dest, filename)
        if os.path.exists(dest_path) and not args.force:
            size = os.path.getsize(dest_path)
            print(f"[skip] {filename} already exists ({size} bytes)")
            continue
        print(f"[get]  {filename}")
        print(f"       {url}")
        try:
            download(url, dest_path)
            print(f"[ok]   {dest_path} ({os.path.getsize(dest_path)} bytes)")
        except Exception as exc:
            print(f"[fail] {filename}: {exc}", file=sys.stderr)
            failed.append(filename)

    if failed:
        print("\nDownload failed for: " + ", ".join(failed), file=sys.stderr)
        return 1

    print("\nDownload process complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
