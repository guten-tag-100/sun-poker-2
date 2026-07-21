#!/usr/bin/env bash
# Launch THIS project's miner on pm2 using identity + manifest from its own .env.
# Fixes the gap where run_miner.sh read unprefixed vars and .env was never sourced.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
[ -f .env ] || { echo ".env not found in $PROJECT_ROOT"; exit 1; }

# export ALL .env vars (incl POKER44_MODEL_* consumed by miner.py for the manifest)
set -a; source .env; set +a
export BT_NO_PARSE_CLI_ARGS=false  # bittensor>=10: opt back into CLI arg parsing

# map POKER44_-prefixed identity to the unprefixed names the miner CLI needs
export WALLET_NAME="${POKER44_WALLET_NAME:?set in .env}"
export HOTKEY="${POKER44_WALLET_HOTKEY:?set in .env}"
export AXON_PORT="${POKER44_AXON_PORT:?set in .env}"
export NETUID="${POKER44_NETUID:-126}"
export PM2_NAME="${POKER44_PM2_NAME:?set in .env}"
export NETWORK="${POKER44_SUBTENSOR_NETWORK:-finney}"
export ALLOWED_VALIDATOR_HOTKEYS="${POKER44_ALLOWED_VALIDATOR_HOTKEYS:-}"

VENV="/root/sun-pokers/miner_env"
export PYTHONPATH="$PROJECT_ROOT"

pm2 delete "$PM2_NAME" 2>/dev/null || true

MINER_ARGS=( --netuid "$NETUID" --wallet.name "$WALLET_NAME" --wallet.hotkey "$HOTKEY" \
             --subtensor.network "$NETWORK" --axon.port "$AXON_PORT" --logging.debug )
if [ -n "$ALLOWED_VALIDATOR_HOTKEYS" ]; then
  read -r -a VH <<< "$ALLOWED_VALIDATOR_HOTKEYS"
  MINER_ARGS+=( --blacklist.allowed_validator_hotkeys "${VH[@]}" )
else
  MINER_ARGS+=( --blacklist.force_validator_permit )
fi

pm2 start ./neurons/miner.py --name "$PM2_NAME" --interpreter "$VENV/bin/python" \
  --cwd "$PROJECT_ROOT" -- "${MINER_ARGS[@]}"
pm2 save
echo "started $PM2_NAME wallet=$WALLET_NAME/$HOTKEY netuid=$NETUID port=$AXON_PORT"
