#!/bin/bash
# Label every day in a LOBSTER level-N .7z archive, one day at a time.
#
#   label_archive.sh ARCHIVE.7z OUTDIR [MAX_DAYS] [LEVELS]
#
# Environment: SEVENZ (7z binary), PYTHON (python with pandas/numpy), RATE (1-in-N
# probe sampling, default 5).
set -euo pipefail
ARCHIVE="$1"; OUT="$2"; MAX_DAYS="${3:-0}"; LEVELS="${4:-10}"
PYTHON="${PYTHON:-python3}"; RATE="${RATE:-5}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LABELLER="$HERE/../python/lobster_labels.py"
SCRATCH="$(mktemp -d "${TMPDIR:-/var/tmp}/qlabels.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
mkdir -p "$OUT"

if [ -z "${SEVENZ:-}" ]; then
  for cand in /usr/bin/7za /usr/bin/7z 7za 7z; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" i >/dev/null 2>&1; then
      SEVENZ="$cand"; break
    fi
  done
fi

if [ -n "${SEVENZ:-}" ]; then
  mapfile -t MSGS < <("$SEVENZ" l -ba "$ARCHIVE" | awk '{print $NF}' | grep "_message_${LEVELS}\.csv$" | sort)
else
  mapfile -t MSGS < <("$PYTHON" -c "import py7zr, sys; a=py7zr.SevenZipFile(sys.argv[1]); print('\n'.join(sorted(n for n in a.getnames() if n.endswith('_message_${LEVELS}.csv'))))" "$ARCHIVE")
fi
echo "$(basename "$ARCHIVE"): ${#MSGS[@]} days"
if [ "${#MSGS[@]}" -eq 0 ]; then
  echo "Error: no _message_${LEVELS}.csv files found in $ARCHIVE" >&2
  exit 1
fi
n=0
for M in "${MSGS[@]}"; do
  B="$(basename "$M")"
  TICKER="${B%%_*}"; DATE="$(echo "$B" | cut -d_ -f2)"
  DEST="$OUT/${TICKER}_${DATE}.csv.gz"
  if [ -s "$DEST" ]; then echo "skip $DEST"; continue; fi
  O="${M/_message_/_orderbook_}"
  if [ -n "${SEVENZ:-}" ]; then
    "$SEVENZ" e -y -bd -o"$SCRATCH" "$ARCHIVE" "$M" "$O" > /dev/null
  else
    "$PYTHON" -c "import py7zr, sys; a=py7zr.SevenZipFile(sys.argv[1]); a.extract(path=sys.argv[2], targets=[sys.argv[3], sys.argv[4]])" "$ARCHIVE" "$SCRATCH" "$M" "$O"
    find "$SCRATCH" -mindepth 2 -type f -exec mv -t "$SCRATCH" {} +
  fi
  "$PYTHON" "$LABELLER" "$SCRATCH/$(basename "$M")" "$SCRATCH/labels.csv" \
      --orderbook "$SCRATCH/$(basename "$O")" --levels "$LEVELS" --rate "$RATE" \
      | sed "s/^/  $DATE /"
  gzip -c "$SCRATCH/labels.csv" > "$DEST.tmp" && mv "$DEST.tmp" "$DEST"
  rm -f "$SCRATCH"/*
  n=$((n + 1))
  if [ "$MAX_DAYS" -gt 0 ] && [ "$n" -ge "$MAX_DAYS" ]; then break; fi
done
