#!/usr/bin/env bash
# Create or refresh the pty_daps conda environment for DAPS prior training.
# Usage (from DAPS/):  bash scripts/setup_pty_daps.sh
set -eo pipefail

ENV_NAME="pty_daps"
DAPS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DAPS_DIR"

echo "=== DAPS environment setup: ${ENV_NAME} ==="

# Remove legacy broken env if it exists.
if conda env list | awk '{print $1}' | grep -qx "daps"; then
    echo "Removing broken 'daps' environment..."
    conda env remove -n daps -y
fi

# Create pty_daps if missing.
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Creating conda env '${ENV_NAME}' (python 3.11)..."
    conda create -n "${ENV_NAME}" python=3.11 pip -y
else
    echo "Conda env '${ENV_NAME}' already exists; refreshing packages in-place."
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

PY="$(which python)"
echo "Using Python: ${PY}"

# PyTorch via pip only (avoids conda/pip mix that caused segfaults on macOS ARM).
echo "Installing PyTorch + torchvision (pip, Apple Silicon wheel)..."
"${PY}" -m pip install --upgrade pip
"${PY}" -m pip install --no-cache-dir torch torchvision

echo "Installing DAPS requirements..."
"${PY}" -m pip install --no-cache-dir -r requirements.txt

echo ""
echo "=== Verification ==="
"${PY}" -c "
import torch
print('torch', torch.__version__, 'mps=', torch.backends.mps.is_available())
import pytorch_lightning as pl
print('pytorch-lightning', pl.__version__)
import h5py, omegaconf, einops, wandb
print('h5py, omegaconf, einops, wandb: OK')
"

echo ""
echo "=== Done ==="
echo "Activate with:  conda activate ${ENV_NAME}"
echo "Train 3D prior:"
echo "  cd ${DAPS_DIR}"
echo "  NUM_WORKERS=0 WANDB_MODE=disabled python train_diffraction_ddpm.py \\"
echo "    --config configs/model/vstack3d_edm.yaml \\"
echo "    --data-config configs/data/abtem-vstack.yaml"
