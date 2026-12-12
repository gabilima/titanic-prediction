"""Download the Titanic training set (891 passengers, Kaggle `train.csv` columns).

The file comes from a public GitHub mirror and is checked against a SHA-256 hash.
If you prefer the original, download `train.csv` from
https://www.kaggle.com/competitions/titanic/data and save it to data/raw/train.csv.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
SHA256 = "4a437fde05fe5264e1701a7387ac6fb75393772ba38bb2c9c566405af5af4bd7"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the Titanic training data.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/train.csv"))
    args = parser.parse_args()

    with urllib.request.urlopen(URL, timeout=30) as response:
        content = response.read()

    digest = hashlib.sha256(content).hexdigest()
    if digest != SHA256:
        print(f"Checksum mismatch: expected {SHA256}, got {digest}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    print(f"Saved {len(content):,} bytes to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
