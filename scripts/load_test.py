"""Run the load test scenarios one after another and print a Markdown table.

Start the API first (for example `docker compose up -d api`), then:

    python scripts/load_test.py --host http://localhost:8000 --duration 60s

Needs the `load` extra: pip install -e ".[load]".
"""

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

LOCUSTFILE = Path(__file__).resolve().parent.parent / "loadtest" / "locustfile.py"

# (scenario label, locust user class, concurrent users)
SCENARIOS = [
    ("1 passenger per request", "SinglePredictUser", 1),
    ("1 passenger per request", "SinglePredictUser", 10),
    ("1 passenger per request", "SinglePredictUser", 50),
    ("100 passengers per request", "BatchPredictUser", 1),
    ("100 passengers per request", "BatchPredictUser", 10),
]


def run(host: str, user_class: str, users: int, duration: str, workdir: Path) -> dict:
    prefix = workdir / f"{user_class}_{users}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "locust",
            "-f",
            str(LOCUSTFILE),
            "--host",
            host,
            "--headless",
            "--users",
            str(users),
            "--spawn-rate",
            str(users),
            "--run-time",
            duration,
            "--csv",
            str(prefix),
            "--only-summary",
            "--skip-log",
            user_class,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with open(f"{prefix}_stats.csv", newline="") as f:
        return next(row for row in csv.DictReader(f) if row["Name"] == "Aggregated")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="http://localhost:8000")
    parser.add_argument("--duration", default="60s", help="Run time per scenario")
    args = parser.parse_args()

    print(
        "| Scenario | Concurrent users | Requests/s | Passengers/s "
        "| p50 (ms) | p95 (ms) | p99 (ms) | Errors |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    with tempfile.TemporaryDirectory() as tmp:
        for label, user_class, users in SCENARIOS:
            row = run(args.host, user_class, users, args.duration, Path(tmp))
            rps = float(row["Requests/s"])
            per_request = 100 if user_class == "BatchPredictUser" else 1
            errors = f"{int(row['Failure Count'])} / {int(row['Request Count'])}"
            print(
                f"| {label} | {users} | {rps:,.0f} | {rps * per_request:,.0f} | "
                f"{row['50%']} | {row['95%']} | {row['99%']} | {errors} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
