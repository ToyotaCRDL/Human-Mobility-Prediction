#!/usr/bin/env bash
set -Eeuo pipefail

# Download every dataset repository in the Massive-STEPS Point-of-Interest
# Check-in Dataset collection and store them as:
#
#   Massive-STEPS/
#     data/
#       bandung/
#       beijing/
#       new_york/
#       ...
#
# Also move ./mapping.csv into Massive-STEPS/mapping.csv after downloads finish.
#
# Usage:
#   chmod +x download_massive_steps_all_fixed.sh
#   ./download_massive_steps_all_fixed.sh [output_root]
#
# Default output_root:
#   ./Massive-STEPS
#
# Environment variables:
#   HF_TOKEN=...          Hugging Face token, required only for private/gated repos.
#   COLLECTION_SLUG=...   Override the Hugging Face collection slug.
#   REVISION=main         Repository revision to download.
#   DRY_RUN=1             Show repo -> output directory mapping without downloading.
#   KEEP_GOING=1          Continue after failed repositories; failures are logged.
#   USE_VENV=auto         auto, 1, or 0. auto uses existing huggingface_hub first,
#                         then tries to create a venv.
#   VENV_DIR=...          Virtual environment path when a venv is used.
#                         Default: ~/.cache/massive_steps_hf_venv
#   MAX_WORKERS=8         Parallel workers used by huggingface_hub.snapshot_download.

COLLECTION_SLUG="${COLLECTION_SLUG:-CRUISEResearchGroup/massive-steps-point-of-interest-check-in-dataset}"
OUT_ROOT="${1:-${OUT_ROOT:-./Massive-STEPS}}"
REVISION="${REVISION:-main}"
DRY_RUN="${DRY_RUN:-0}"
KEEP_GOING="${KEEP_GOING:-0}"
USE_VENV="${USE_VENV:-auto}"
MAX_WORKERS="${MAX_WORKERS:-8}"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2
}

fatal() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

python_has_hub() {
  local py="$1"
  "$py" - <<'PY' >/dev/null 2>&1
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("huggingface_hub") else 1)
PY
}

if ! command -v python3 >/dev/null 2>&1; then
  fatal "python3 is required."
fi

case "$USE_VENV" in
  auto|1|0) ;;
  *) fatal "USE_VENV must be one of: auto, 1, 0" ;;
esac

mkdir -p "$OUT_ROOT/data" "$OUT_ROOT/.download"
OUT_ROOT="$(cd "$OUT_ROOT" && pwd -P)"
DATA_DIR="$OUT_ROOT/data"
STATE_DIR="$OUT_ROOT/.download"

SYSTEM_PY="${PYTHON:-python3}"
PY=""

if [[ "$USE_VENV" != "1" ]] && python_has_hub "$SYSTEM_PY"; then
  PY="$SYSTEM_PY"
  log "Using existing Python package: huggingface_hub"
fi

if [[ -z "$PY" && "$USE_VENV" != "0" ]]; then
  if [[ -n "${VENV_DIR:-}" ]]; then
    VENV_PATH="$VENV_DIR"
  else
    CACHE_HOME="${XDG_CACHE_HOME:-${HOME:-$OUT_ROOT/.download}/.cache}"
    VENV_PATH="$CACHE_HOME/massive_steps_hf_venv"
  fi

  if [[ ! -x "$VENV_PATH/bin/python" ]]; then
    log "Creating Python virtual environment: $VENV_PATH"
    if ! "$SYSTEM_PY" -m venv "$VENV_PATH"; then
      rm -rf "$VENV_PATH"
      if [[ "$USE_VENV" == "1" ]]; then
        cat >&2 <<MSG
ERROR: failed to create a Python virtual environment.

On Ubuntu/Debian, install the venv package that matches your Python version, then rerun this script. For example:
  sudo apt update
  sudo apt install -y python3.12-venv

If your default python3 is not 3.12, check it with:
  python3 -V

Then remove the partial venv before retrying:
  rm -rf "$VENV_PATH"
MSG
        exit 1
      fi
      log "venv creation failed; trying to continue without a venv"
    fi
  fi

  if [[ -x "$VENV_PATH/bin/python" ]]; then
    PY="$VENV_PATH/bin/python"
    log "Installing/updating huggingface_hub in the virtual environment"
    "$PY" -m pip install --upgrade pip >/dev/null
    "$PY" -m pip install --upgrade huggingface_hub >/dev/null
  fi
fi

if [[ -z "$PY" ]]; then
  if python_has_hub "$SYSTEM_PY"; then
    PY="$SYSTEM_PY"
    log "Using existing system/user Python package: huggingface_hub"
  else
    cat >&2 <<MSG
ERROR: huggingface_hub is not installed, and a virtual environment could not be used.

Recommended fix on Ubuntu/Debian:
  sudo apt update
  sudo apt install -y python3.12-venv
  ./$(basename "$0") "$OUT_ROOT"

If your default python3 is not 3.12, check it with:
  python3 -V

Alternative, if you already manage Python packages outside apt:
  python3 -m pip install --user -U huggingface_hub
  USE_VENV=0 ./$(basename "$0") "$OUT_ROOT"
MSG
    exit 1
  fi
fi

REPO_MAP="$STATE_DIR/repositories.tsv"
FAILED_LIST="$STATE_DIR/failed.txt"
: > "$FAILED_LIST"

log "Fetching dataset list from collection: $COLLECTION_SLUG"
COLLECTION_SLUG="$COLLECTION_SLUG" \
OUT_ROOT="$OUT_ROOT" \
DATA_DIR="$DATA_DIR" \
REPO_MAP="$REPO_MAP" \
FAILED_LIST="$FAILED_LIST" \
REVISION="$REVISION" \
DRY_RUN="$DRY_RUN" \
KEEP_GOING="$KEEP_GOING" \
MAX_WORKERS="$MAX_WORKERS" \
"$PY" - <<'PY'
import os
import re
import sys
from pathlib import Path

from huggingface_hub import get_collection, snapshot_download

slug = os.environ["COLLECTION_SLUG"]
out_root = Path(os.environ["OUT_ROOT"])
data_dir = Path(os.environ["DATA_DIR"])
repo_map_path = Path(os.environ["REPO_MAP"])
failed_list_path = Path(os.environ["FAILED_LIST"])
revision = os.environ.get("REVISION") or "main"
dry_run = os.environ.get("DRY_RUN") == "1"
keep_going = os.environ.get("KEEP_GOING") == "1"
max_workers = int(os.environ.get("MAX_WORKERS") or "8")
token = os.environ.get("HF_TOKEN") or None


def log(message: str) -> None:
    from datetime import datetime
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", file=sys.stderr, flush=True)


def attr(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def city_dir_name(repo_id: str) -> str:
    name = repo_id.rsplit("/", 1)[-1]
    prefix = "Massive-STEPS-"
    if name.startswith(prefix):
        name = name[len(prefix):]
    name = name.casefold().replace("-", "_")
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    if not name:
        raise ValueError(f"could not derive city directory name from repo_id={repo_id!r}")
    return name

try:
    try:
        collection = get_collection(slug, token=token)
    except TypeError:
        collection = get_collection(slug)
except Exception as exc:
    print(f"ERROR: could not fetch collection {slug!r}: {exc}", file=sys.stderr)
    raise SystemExit(2)

items = sorted(collection.items, key=lambda item: attr(item, "position", 0) or 0)
repo_ids: list[str] = []
seen: set[str] = set()
for item in items:
    item_type = attr(item, "item_type", None) or attr(item, "itemType", None)
    item_id = attr(item, "item_id", None) or attr(item, "itemId", None)
    if item_type in {"dataset", "datasets"} and item_id and item_id not in seen:
        repo_ids.append(item_id)
        seen.add(item_id)

if not repo_ids:
    print(f"ERROR: no dataset repositories found in collection {slug!r}.", file=sys.stderr)
    raise SystemExit(3)

rows: list[tuple[str, str, Path]] = []
city_names: set[str] = set()
for repo_id in repo_ids:
    city = city_dir_name(repo_id)
    if city in city_names:
        print(f"ERROR: duplicate output city directory name derived: {city}", file=sys.stderr)
        raise SystemExit(6)
    city_names.add(city)
    rows.append((repo_id, city, data_dir / city))

repo_map_path.write_text(
    "repo_id\tcity\tlocal_dir\n" + "".join(
        f"{repo_id}\t{city}\t{local_dir}\n" for repo_id, city, local_dir in rows
    ),
    encoding="utf-8",
)
failed_list_path.write_text("", encoding="utf-8")

log(f"Found {len(rows)} dataset repositories")
for repo_id, city, local_dir in rows:
    print(f"{repo_id} -> {local_dir}", file=sys.stderr)

if dry_run:
    log("DRY_RUN=1: not downloading files")
    raise SystemExit(0)

failures: list[str] = []
for repo_id, city, local_dir in rows:
    local_dir.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {repo_id} -> {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=str(local_dir),
            token=token,
            max_workers=max_workers,
        )
    except Exception as exc:
        failures.append(repo_id)
        failed_list_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        log(f"FAILED {repo_id}: {exc}")
        if not keep_going:
            print("ERROR: stopping after first failure. Set KEEP_GOING=1 to continue.", file=sys.stderr)
            raise SystemExit(4)
    else:
        log(f"Finished {repo_id} as data/{city}")

if failures:
    print(f"Some downloads failed. See: {failed_list_path}", file=sys.stderr)
    raise SystemExit(5)

log(f"All datasets finished. Output directory: {out_root}")
log(f"City data directory: {data_dir}")
PY

# Move mapping.csv into Massive-STEPS root if present in the current directory.
if [[ -f "./mapping.csv" ]]; then
  mv -f "./mapping.csv" "$OUT_ROOT/mapping.csv"
  log "Moved mapping.csv -> $OUT_ROOT/mapping.csv"
else
  log "mapping.csv not found in current directory"
fi

log "Done. Final structure is under: $OUT_ROOT/data"
