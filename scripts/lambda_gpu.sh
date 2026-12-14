#!/usr/bin/env bash
# Real-GPU recipe table on ONE rented Lambda H100 (~10 min setup, then ~7 h unattended).
# From your Mac (replace IP):
#   rsync -a --exclude data/raw --exclude data/tables --exclude runs --exclude .venv ~/Documents/rsi-race ubuntu@IP:~/
#   ssh ubuntu@IP 'tmux new -d -s sweep "bash ~/rsi-race/scripts/lambda_gpu.sh 2>&1 | tee ~/sweep.log"'
# Check progress:  ssh ubuntu@IP 'tail -3 ~/sweep.log'
# When done (or any time; it resumes):
#   scp ubuntu@IP:~/rsi-race/data/transfer/gpt_table.csv ~/Documents/rsi-race/data/transfer/
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
cd ~
[ -d neon-autoresearch ] || git clone https://github.com/harris-nyc/neon-autoresearch
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
cd ~/neon-autoresearch && uv sync && uv run python -m orchestrator.data_setup
cd ~/rsi-race && uv run --project ~/neon-autoresearch python scripts/gpu_sweep.py --autoresearch ~/neon-autoresearch --out data/transfer/gpt_table.csv
echo "SWEEP DONE"
