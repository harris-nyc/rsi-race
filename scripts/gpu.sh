#!/usr/bin/env bash
# One-command helper for the H100 check. Run from ~/Documents/rsi-race on your Mac.
#   bash scripts/gpu.sh start IP      copy the project to the box and start the sweep (detached; safe to re-run)
#   bash scripts/gpu.sh status        sweep progress (ok / failed runs) and the last log lines
#   bash scripts/gpu.sh fetch         copy the results table back to this Mac
#   bash scripts/gpu.sh confirm ID..  re-run nominated recipes with seeds 1 and 2 (after make gpu-replay)
set -euo pipefail
cd "$(dirname "$0")/.."
SSH_OPTS="-o StrictHostKeyChecking=accept-new -o ConnectTimeout=15"
cmd=${1:-status}
if [ "$cmd" = start ]; then
  [ -n "${2:-}" ] || { echo "usage: bash scripts/gpu.sh start IP"; exit 2; }
  echo "$2" > .gpu_ip
fi
IP=$(cat .gpu_ip 2>/dev/null || true)
[ -n "$IP" ] || { echo "no IP yet: bash scripts/gpu.sh start IP"; exit 2; }
R="ubuntu@$IP"
TABLE=data/transfer/gpt_table.csv
case "$cmd" in
  start)
    rsync -a -e "ssh $SSH_OPTS" --exclude data/raw --exclude data/tables --exclude runs --exclude .venv \
      --exclude .git --exclude "$TABLE" ./ "$R:~/rsi-race/"
    ssh $SSH_OPTS "$R" 'tmux has-session -t sweep 2>/dev/null && echo "sweep already running" ||
      tmux new -d -s sweep "bash ~/rsi-race/scripts/lambda_gpu.sh 2>&1 | tee -a ~/sweep.log"'
    echo "Started on $IP. Setup takes ~10 min; check with: bash scripts/gpu.sh status" ;;
  status)
    ssh $SSH_OPTS "$R" "tail -4 ~/sweep.log ~/confirm.log 2>/dev/null; f=~/rsi-race/$TABLE;
      [ -f \$f ] && echo \"ok: \$(grep -c ',ok,' \$f)   failed: \$(grep -c ',fail,' \$f)   (sweep = 112 runs)\";
      nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader" ;;
  fetch)
    scp $SSH_OPTS "$R:~/rsi-race/$TABLE" "$TABLE"
    echo "copied $(($(wc -l < "$TABLE") - 1)) rows to $TABLE" ;;
  confirm)
    shift; [ $# -gt 0 ] || { echo "usage: bash scripts/gpu.sh confirm ID [ID ...]"; exit 2; }
    ssh $SSH_OPTS "$R" "tmux new -d -s confirm 'cd ~/rsi-race && PATH=\$HOME/.local/bin:\$PATH uv run --project ~/neon-autoresearch python scripts/gpu_sweep.py --autoresearch ~/neon-autoresearch --out $TABLE --ids $* --seeds 1 2 2>&1 | tee -a ~/confirm.log'"
    echo "Confirmation runs started ($(( $# * 2 )) runs, ~4 min each). Then: bash scripts/gpu.sh fetch && make gpu-replay" ;;
  *) echo "usage: bash scripts/gpu.sh start IP | status | fetch | confirm ID..."; exit 2 ;;
esac
