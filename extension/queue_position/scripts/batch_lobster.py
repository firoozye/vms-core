"""Batch LOBSTER requester, downloader, and labeller with quota reporting."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DL = os.path.join(HERE, "download_lobster.py")
DEFAULT_REQ = os.path.join(HERE, "request_lobster.py")


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dir_usage(path: str) -> tuple[int, int]:
    total_bytes, files = 0, 0
    for root, _, fnames in os.walk(path):
        for fn in fnames:
            files += 1
            try:
                total_bytes += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total_bytes, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=None, help="Optional file with one ticker per line")
    ap.add_argument("--labels-dir", default=None, help="Output directory for <TICKER>/<TICKER>_<DATE>.csv.gz")
    ap.add_argument("--list", action="store_true", help="List available archives in your LOBSTER account and exit")
    ap.add_argument("--levels", type=int, default=10, help="LOBSTER depth levels to label (default 10)")
    ap.add_argument("--batch", type=int, default=0, help="Max archives to process in this run (0 = all)")
    ap.add_argument("--max-days", type=int, default=0, help="Max days per archive (0 = all)")
    ap.add_argument("--download-only", action="store_true", help="Download .7z into --archive-dir without labelling")
    ap.add_argument("--archive-dir", default=None, help="Directory for .7z files (default: temp dir unless --download-only)")
    ap.add_argument("--keep-archive", action="store_true", help="Do not delete local .7z after labelling")
    ap.add_argument("--delete-remote", action="store_true", help="Delete archive from php.lobsterdata.com after labelling")
    ap.add_argument("--request", action="store_true", help="Submit LOBSTER requests for unqueued tickers (up to --batch)")
    ap.add_argument("--start-date", default="2026-03-01", help="Request start date YYYY-MM-DD (default 2026-03-01)")
    ap.add_argument("--end-date", default="2026-06-30", help="Request end date YYYY-MM-DD (default 2026-06-30)")
    ap.add_argument("--downloader", default=DEFAULT_DL, help="Path to download_lobster.py")
    ap.add_argument("--requester", default=DEFAULT_REQ, help="Path to request_lobster.py")
    a = ap.parse_args(argv)

    email = os.getenv("LOBSTER_USER")
    password = os.getenv("LOBSTER_PWD")
    if not email or not password:
        print("Error: set LOBSTER_USER and LOBSTER_PWD in your environment.", file=sys.stderr)
        sys.exit(1)

    target_tickers = None
    if a.tickers:
        with open(a.tickers) as f:
            target_tickers = {ln.strip().upper() for ln in f if ln.strip() and not ln.startswith("#")}

    if not a.list and not a.labels_dir:
        print("Error: --labels-dir is required unless --list is used.", file=sys.stderr)
        sys.exit(1)
    if a.labels_dir:
        os.makedirs(a.labels_dir, exist_ok=True)
    if a.download_only and not a.archive_dir:
        print("Error: --download-only requires --archive-dir.", file=sys.stderr)
        sys.exit(1)

    dl = load_mod(a.downloader, "download_lobster")
    session = dl.login_lobster(email, password)
    datasets = dl.list_archive(session)

    if a.list:
        print(f"\n{'ID':<10} | {'Symbol':<10} | {'Start Date':<12} | {'End Date':<12} | {'Levels':<8} | {'Size (KB)':<10}")
        print("-" * 72)
        for d in datasets:
            print(f"{d['id']:<10} | {d['symbol']:<10} | {d['start_date']:<12} | {d['end_date']:<12} | {d['level']:<8} | {d['size']:<10}")
        return

    if a.request:
        if not target_tickers:
            print("Error: --request requires --tickers.", file=sys.stderr)
            sys.exit(1)
        req_mod = load_mod(a.requester, "request_lobster")
        queued = {d["symbol"].upper() for d in datasets if str(d["level"]) == str(a.levels)}
        ordered = [ln.strip().upper() for ln in open(a.tickers) if ln.strip() and not ln.startswith("#")]
        sent = 0
        for sym in ordered:
            if sym in queued or glob.glob(os.path.join(a.labels_dir, sym, f"{sym}_*.csv.gz")):
                continue
            if req_mod.submit_request(session, sym, a.start_date, a.end_date, a.levels):
                sent += 1
            if a.batch > 0 and sent >= a.batch:
                break
        print(f"Submitted {sent} requests. Check readiness with download_lobster.py --list, then run without --request.")
        return

    label_sh = os.path.join(HERE, "label_archive.sh")
    processed = 0
    for d in datasets:
        sym = d["symbol"].upper()
        if target_tickers is not None and sym not in target_tickers:
            continue
        if str(d["level"]) != str(a.levels):
            continue
        existing = glob.glob(os.path.join(a.labels_dir, sym, f"{sym}_*.csv.gz"))
        if existing and not a.download_only:
            print(f"[skip] {sym} (id={d['id']}): {len(existing)} labelled days already in {a.labels_dir}")
            continue

        with tempfile.TemporaryDirectory(prefix=f"lobster_{sym}_") as tmp:
            arch_dir = a.archive_dir or tmp
            os.makedirs(arch_dir, exist_ok=True)
            arch_path = os.path.join(arch_dir, f"{sym}_{d['start_date']}_{d['end_date']}_{d['level']}.7z")

            print(f"\n=== [{processed + 1}] {sym} (id={d['id']}, {d['start_date']}..{d['end_date']}, {d['size']} KB) ===", flush=True)
            if not os.path.exists(arch_path):
                ok = dl.download_file(session, d["url"], arch_path)
                if not ok:
                    print(f"[error] failed downloading {sym} id={d['id']}", file=sys.stderr)
                    continue

            if not a.download_only:
                ticker_out = os.path.join(a.labels_dir, sym)
                os.makedirs(ticker_out, exist_ok=True)
                subprocess.run(
                    ["bash", label_sh, arch_path, ticker_out, str(a.max_days), str(a.levels)],
                    check=True,
                )
                if not a.keep_archive and a.archive_dir is not None and os.path.exists(arch_path):
                    os.remove(arch_path)
                if a.delete_remote:
                    dl.delete_archive(session, d["id"])

            nbytes, nfiles = dir_usage(a.labels_dir)
            print(f"[quota] {a.labels_dir}: {nbytes / (1024**3):.2f} GB across {nfiles} files", flush=True)

        processed += 1
        if a.batch > 0 and processed >= a.batch:
            print(f"\nStopped after --batch {a.batch} archives. Inspect quota and re-run to continue.")
            break

    if processed == 0:
        print("No matching unlabelled archives found.")


if __name__ == "__main__":
    main()
