#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

BATCH_DIR="${SCRIPT_DIR}/batch"
CONFIG_DIR="${BATCH_DIR}/config"

# Map each config file to batch/<config-name>/ through the --batch handling in train and test.

if [[ ! -d "${CONFIG_DIR}" ]]; then
  echo "batch config directory not found: ${CONFIG_DIR}" >&2
  exit 1
fi

shopt -s nullglob
CONFIG_FILES=("${CONFIG_DIR}"/*.yaml)
shopt -u nullglob

if [[ ${#CONFIG_FILES[@]} -eq 0 ]]; then
  echo "no config files found in ${CONFIG_DIR}" >&2
  exit 1
fi

export LC_ALL=C
# Process configs in stable lexical order so checkpoint folders stay reproducible.
for config_path in "${CONFIG_FILES[@]}"; do
  config_name="$(basename "${config_path%.*}")"
  output_dir="${BATCH_DIR}/${config_name}"
  mkdir -p "${output_dir}"

  echo "=== [${config_name}] train_predict.py ==="
  python3 train_predict.py --config "${config_path}" --batch "${BATCH_DIR}"

  echo "=== [${config_name}] test_predict.py ==="
  python3 test_predict.py --config "${config_path}" --batch "${BATCH_DIR}"
done
