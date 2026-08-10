"""Write instruments/sp500.txt as a subset of an existing broad dataset.

Lets a model trained on the wide universe be evaluated on the S&P 500 alone,
which is the configuration that matters if the names actually traded are index
constituents. Training on 3,000 names buys a larger cross-section for the model
to learn from; evaluating on 500 answers whether that learning transfers to the
subset in question.

No download: every S&P 500 constituent that made the liquidity cut is already
in the binary store, so this only writes a second instruments file pointing at
the same data.

Usage:
    python write_sp500_subset.py
    python write_sp500_subset.py --name sp500 --source broad
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
logger = logging.getLogger("sp500_subset")

QLIB_ROOT = Path(
    os.environ.get("QLIB_US_ROOT", Path.home() / ".qlib" / "qlib_data" / "us_data")
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Write an S&P 500 instruments file scoped to an existing dataset"
    )
    parser.add_argument("--qlib-dir", default=str(QLIB_ROOT))
    parser.add_argument("--source", default="broad", help="Instruments file to subset")
    parser.add_argument("--name", default="sp500", help="Instruments file to write")
    args = parser.parse_args()

    from us_qlib_data import fetch_sp500_constituents

    instruments_dir = Path(args.qlib_dir) / "instruments"
    source_path = instruments_dir / f"{args.source}.txt"

    if not source_path.is_file():
        logger.error("source universe not found: %s", source_path)
        return 1

    # symbol -> full "symbol\tstart\tend" line, so the subset inherits the
    # exact date ranges already recorded for the binary store.
    available: dict[str, str] = {}
    for line in source_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            available[line.split("\t")[0]] = line

    constituents = [ticker for ticker, _ in fetch_sp500_constituents()]

    kept = [available[t] for t in constituents if t in available]
    missing = [t for t in constituents if t not in available]

    if not kept:
        logger.error("no S&P 500 constituents found in %s", args.source)
        return 1

    # A handful of misses is expected: a constituent can fail the liquidity or
    # price filter, or be too recently added to have history. A large gap means
    # the source universe is not what it claims to be.
    coverage = len(kept) / len(constituents)
    if coverage < 0.90:
        logger.error(
            "only %.0f%% of constituents are present (%d/%d); the source "
            "universe looks wrong rather than merely filtered",
            coverage * 100, len(kept), len(constituents),
        )
        return 1

    output = instruments_dir / f"{args.name}.txt"
    output.write_text("\n".join(kept) + "\n", encoding="utf-8")

    logger.info(
        "wrote %s: %d of %d constituents (%.0f%%)",
        output, len(kept), len(constituents), coverage * 100,
    )
    if missing:
        logger.info(
            "absent from %s: %s%s",
            args.source,
            ", ".join(missing[:10]),
            " ..." if len(missing) > 10 else "",
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
