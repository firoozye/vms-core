# LOBSTER Acquisition & Labelling Pipeline (`extension/queue_position/scripts/`)

This directory automates requesting, downloading, and labelling LOBSTER archives while keeping disk and file-count usage low and preserving raw `.7z` provenance. Because `php.lobsterdata.com` compiles archives asynchronously on the server and enforces an account queue limit, a human runs the pipeline in batches.

## Prerequisites

1. Set your LOBSTER credentials in your environment:
   ```bash
   export LOBSTER_USER="your_email@example.com"
   export LOBSTER_PWD="your_password"
   ```
2. Install Python dependencies (`numpy`, `pandas`, `requests`, `beautifulsoup4`, `py7zr`) and ensure `7za` or `7z` is on `PATH` (if not, `label_archive.sh` falls back to `py7zr`).

## Step-by-Step Workflow

### 1. Request a Batch of Tickers
Submit requests for up to `--batch N` tickers from a list (skipping any already queued online or already labelled on disk):
```bash
python3 extension/queue_position/scripts/batch_lobster.py \
  --tickers extension/queue_position/python/tickers_l10_additions.txt \
  --labels-dir data/queue_labels/l10 \
  --request --batch 20
```
*(Default dates are `2026-03-01` to `2026-06-30` at `--levels 10`; override with `--start-date`, `--end-date`, and `--levels`.)*

### 2. Wait for Server-Side Compilation
LOBSTER builds archives asynchronously. Poll readiness with:
```bash
python3 extension/queue_position/scripts/batch_lobster.py --list
```

### 3. Download, Label, and Clear Remote Queue
Once archives appear in `--list`, download each `.7z` into `data/archives/`, extract and label one day at a time in `$TMPDIR` into compressed `data/queue_labels/l10/<TICKER>/<TICKER>_<DATE>.csv.gz` files, keep the raw `.7z` for provenance (`--keep-archive`), delete the remote copy from `php.lobsterdata.com` (`--delete-remote`) to free account quota, and print running disk/file usage:
```bash
python3 extension/queue_position/scripts/batch_lobster.py \
  --tickers extension/queue_position/python/tickers_l10_additions.txt \
  --labels-dir data/queue_labels/l10 \
  --archive-dir data/archives \
  --keep-archive --delete-remote
```
Repeat Steps 1–3 until all tickers in the list are labelled (already-labelled tickers are skipped automatically).

### 4. Full-Depth (`--level 0`) Single-Stock Checks
For full-depth validation without level-10 censoring, request specific tickers directly with `request_lobster.py`:
```bash
python3 extension/queue_position/scripts/request_lobster.py \
  CSCO INTC BAC --start-date 2026-08-02 --end-date 2026-08-09 --level 0
```

## Individual Utilities

- **`request_lobster.py`**: Submits new dataset requests to `php.lobsterdata.com`.
- **`download_lobster.py`**: Lists (`--list`), downloads (`--id`), extracts (`--extract`), or deletes (`--delete <ID>`, `--delete-level 10`) archives in your LOBSTER account.
- **`label_archive.sh`**: Extracts one day at a time from a `.7z` archive into `$TMPDIR`, runs `lobster_labels.py`, writes `<TICKER>_<DATE>.csv.gz`, and removes temporary raw CSVs.
- **`batch_lobster.py`**: Orchestrates the above with `--request`, `--list`, `--batch`, `--keep-archive`, `--delete-remote`, and quota reporting.

> **Data Licensing Reminder:** Raw `.7z` archives and labelled `.csv.gz` files are derived from licensed LOBSTER/NASDAQ data and are git-ignored by `vms-core/.gitignore`. Never commit them to version control.
