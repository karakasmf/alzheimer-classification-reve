#!/usr/bin/env bash
# Clone the foundation-model repositories used by the benchmarks at the commits the
# wrappers were written against. Run from the repository root:  bash scripts/fetch_benchmarks.sh
set -euo pipefail

clone_at() {  # url  target_dir  commit
  local url="$1" dir="$2" commit="$3"
  if [ -d "$dir/.git" ]; then
    echo "[skip] $dir already exists"
  else
    git clone "$url" "$dir"
  fi
  git -C "$dir" checkout --quiet "$commit"
  echo "[ok] $dir @ $commit"
}

clone_at https://github.com/ycq091044/BIOT       benchmark/BIOT/repo   d138e32634e52ae9fa6ec98ac9c4087b14ca869a
clone_at https://github.com/935963004/LaBraM    benchmark/LaBraM/repo c431221e6cfd23dbfa9950e0180682fb322b0548
clone_at https://github.com/DL4mHealth/LEAD     benchmark/LEAD/repo   ec35aadb1bc068fcacdcd8d036964514ca2a708f

echo
echo "Checkpoints:"
echo "  BIOT   : included in the BIOT repository (pretrained-models/EEG-six-datasets-18-channels.ckpt)"
echo "  LaBraM : included in the LaBraM repository (checkpoints/labram-base.pth)"
echo "  LEAD   : download the LEADv2 P-Base checkpoint as described in the LEAD repository README"
echo "           and save it as benchmark/LEAD/checkpoints/checkpoint.pth (or set LEAD_CKPT)"
