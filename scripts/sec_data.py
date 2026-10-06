r"""SEC EDGAR data for the second replication batch: insider trades, filing dates, XBRL financials.

Everything lands in cache/sec/ (gitignored) as compact parquet files; the bulk zips are deleted after
extraction. Only companies in the broad universe are kept.

    insider_ps.parquet   Form 4 open-market purchases (P) and sales (S), with the reporting owner's role
                         (SEC Insider Transactions Data Sets, one zip per quarter)
    filings.parquet      8-K (with item numbers), 10-Q, 10-K and amendments: filing date, acceptance time,
                         report date (bulk submissions.zip)
    facts.parquet        a handful of XBRL concepts (net income, revenue, equity, EPS, shares outstanding)
                         with their filing dates (bulk companyfacts.zip)

SEC requires a User-Agent that names the requester and gives a contact address. It is read from the
SEC_USER_AGENT environment variable and never written to the repository:

    $env:SEC_USER_AGENT = "your-project-name you@example.com"
    .\.venv\Scripts\python.exe scripts\sec_data.py tickers
    .\.venv\Scripts\python.exe scripts\sec_data.py insider      # ~47 quarterly zips, ~10 MB each
    .\.venv\Scripts\python.exe scripts\sec_data.py filings      # 1.6 GB zip, deleted afterwards
    .\.venv\Scripts\python.exe scripts\sec_data.py facts        # 1.4 GB zip, deleted afterwards
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

REPO = Path(__file__).resolve().parent.parent
SEC_DIR = REPO / "cache" / "sec"
BROAD_FILE = Path.home() / ".qlib" / "qlib_data" / "us_data" / "instruments" / "broad.txt"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
INSIDER_URLS = [  # SEC moved the newer quarters (2026q2 on) to a second directory
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{year}q{q}_form345.zip",
    "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{year}q{q}_form345.zip",
]
SUBMISSIONS_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
INSIDER_FIRST = (2014, 1)
FILING_FORMS = {"8-K", "8-K/A", "10-Q", "10-Q/A", "10-K", "10-K/A", "10-KT", "10-KT/A"}
CONCEPTS = {
    "us-gaap": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic",
                "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                "EarningsPerShareBasic", "EarningsPerShareDiluted",
                "WeightedAverageNumberOfSharesOutstandingBasic", "CommonStockSharesOutstanding"],
    "dei": ["EntityCommonStockSharesOutstanding"],
}


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in ua:
        sys.exit("Set SEC_USER_AGENT to 'project-name contact@address' (SEC requires a contact).")
    return ua


def download(url: str, dest: Path) -> bool:
    """Stream url to dest; False on 404 (dataset not published yet)."""
    headers = {"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"}
    for attempt in range(3):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                tmp.replace(dest)
                return True
        except requests.RequestException as exc:
            print(f"  retry {attempt + 1}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}")


def broad_ciks() -> dict[str, int]:
    """broad ticker -> CIK (every mapped ticker; one-ticker-per-company is decided by each test)."""
    path = SEC_DIR / "company_tickers.json"
    if not path.exists():
        SEC_DIR.mkdir(parents=True, exist_ok=True)
        download(TICKERS_URL, path)
    table = json.loads(path.read_text(encoding="utf-8"))
    sec = {v["ticker"].upper(): int(v["cik_str"]) for v in table.values()}
    out = {}
    for line in BROAD_FILE.read_text(encoding="utf-8").splitlines():
        sym = line.split("\t")[0].strip().upper()
        for cand in (sym, sym.replace("-", "."), sym.replace("_", "."), sym.replace("-", "")):
            if cand in sec:
                out[sym] = sec[cand]
                break
    return out


# ---------------------------------------------------------------- insider

def _insider_quarter(path: Path, ciks: set[int]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        read = lambda name, cols: pd.read_csv(z.open(name), sep="\t", dtype=str, usecols=cols,  # noqa: E731
                                              quoting=3, on_bad_lines="skip")
        sub = read("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
                                      "ISSUERTRADINGSYMBOL"])
        sub = sub[pd.to_numeric(sub["ISSUERCIK"], errors="coerce").isin(ciks)]
        trans = read("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                            "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD",
                                            "EQUITY_SWAP_INVOLVED"])
        trans = trans[trans["TRANS_CODE"].isin(["P", "S"])]
        owner = read("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP",
                                            "RPTOWNER_TITLE"])
    rel = owner.groupby("ACCESSION_NUMBER").agg(
        owners=("RPTOWNERCIK", "nunique"),
        relationship=("RPTOWNER_RELATIONSHIP", lambda s: ",".join(sorted(set(",".join(s.dropna()).split(","))))),
        title=("RPTOWNER_TITLE", lambda s: "; ".join(s.dropna().unique())),
    ).reset_index()
    df = trans.merge(sub, on="ACCESSION_NUMBER").merge(rel, on="ACCESSION_NUMBER", how="left")
    return df


def build_insider() -> None:
    ciks = set(broad_ciks().values())
    zdir = SEC_DIR / "insider_zip"
    zdir.mkdir(parents=True, exist_ok=True)
    parts_dir = SEC_DIR / "insider_parts"
    parts_dir.mkdir(exist_ok=True)
    year, q = INSIDER_FIRST
    while True:
        part = parts_dir / f"{year}q{q}.parquet"
        if not part.exists():
            zpath = zdir / f"{year}q{q}_form345.zip"
            if not zpath.exists() and not any(download(u.format(year=year, q=q), zpath) for u in INSIDER_URLS):
                print(f"{year}q{q}: not published yet, stop", flush=True)
                break
            df = _insider_quarter(zpath, ciks)
            df.to_parquet(part)
            zpath.unlink()
            print(f"{year}q{q}: {len(df)} P/S rows", flush=True)
            time.sleep(0.5)
        year, q = (year + 1, 1) if q == 4 else (year, q + 1)
    parts = [pd.read_parquet(p) for p in sorted(parts_dir.glob("*.parquet"))]
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(SEC_DIR / "insider_ps.parquet")
    dates = pd.to_datetime(out["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    print(f"insider_ps.parquet: {len(out)} rows, filing dates {dates.min().date()} ~ {dates.max().date()}, "
          f"unparsed {int(dates.isna().sum())}", flush=True)


# ---------------------------------------------------------------- filings

def build_filings() -> None:
    ciks = set(broad_ciks().values())
    zpath = SEC_DIR / "submissions.zip"
    if not zpath.exists():
        print("downloading submissions.zip ...", flush=True)
        download(SUBMISSIONS_URL, zpath)
    cols = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "items"]
    rows = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.startswith("CIK") or int(name[3:13]) not in ciks:
                continue
            data = json.loads(z.read(name))
            block = data["filings"]["recent"] if "filings" in data else data
            frame = pd.DataFrame({c: block.get(c, []) for c in cols})
            frame = frame[frame["form"].isin(FILING_FORMS)]
            frame.insert(0, "cik", int(name[3:13]))
            rows.append(frame)
    out = pd.concat(rows, ignore_index=True).drop_duplicates("accessionNumber")
    out.to_parquet(SEC_DIR / "filings.parquet")
    zpath.unlink()
    print(f"filings.parquet: {len(out)} rows, {out['cik'].nunique()} companies, "
          f"{out['filingDate'].min()} ~ {out['filingDate'].max()}", flush=True)


# ---------------------------------------------------------------- facts

def build_facts() -> None:
    ciks = set(broad_ciks().values())
    zpath = SEC_DIR / "companyfacts.zip"
    if not zpath.exists():
        print("downloading companyfacts.zip ...", flush=True)
        download(FACTS_URL, zpath)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.startswith("CIK") or int(name[3:13]) not in ciks:
                continue
            facts = json.loads(z.read(name)).get("facts", {})
            for taxonomy, concepts in CONCEPTS.items():
                for concept in concepts:
                    node = facts.get(taxonomy, {}).get(concept)
                    if not node:
                        continue
                    for unit, values in node.get("units", {}).items():
                        frame = pd.DataFrame(values)
                        frame["cik"], frame["concept"], frame["unit"] = int(name[3:13]), concept, unit
                        rows.append(frame)
    out = pd.concat(rows, ignore_index=True)
    keep = ["cik", "concept", "unit", "start", "end", "val", "accn", "fy", "fp", "form", "filed", "frame"]
    out = out[[c for c in keep if c in out.columns]]
    out.to_parquet(SEC_DIR / "facts.parquet")
    zpath.unlink()
    print(f"facts.parquet: {len(out)} rows, {out['cik'].nunique()} companies", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["tickers", "insider", "filings", "facts"])
    ap.add_argument("--universe-file", default=None,
                    help="instruments file whose tickers to cover (default: today's broad.txt); "
                         "scripts/pead_backfill.py uses every listing, so its sample is not picked by "
                         "today's liquidity")
    ap.add_argument("--out-dir", default=None,
                    help="write here instead of cache/sec, leaving the caches finished tests read untouched")
    args = ap.parse_args()
    global SEC_DIR, BROAD_FILE
    if args.universe_file:
        BROAD_FILE = Path(args.universe_file)
    if args.out_dir:
        SEC_DIR = Path(args.out_dir)
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    if args.what == "tickers":
        m = broad_ciks()
        print(f"{len(m)} broad tickers mapped to {len(set(m.values()))} CIKs")
    elif args.what == "insider":
        build_insider()
    elif args.what == "filings":
        build_filings()
    else:
        build_facts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
