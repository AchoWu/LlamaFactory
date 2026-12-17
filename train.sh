set -eo pipefail

trap '
    echo ""
    echo "============================================================"
    echo "[$(date "+%F %T")] Script exiting, start GPU occupation..."
    echo "============================================================"
    python /group/40143/howu/LlamaFactory/test_gpu.py
' EXIT INT TERM

REPO=/group/40143/howu/LlamaFactory
RUN=qwen3.5-0.8b_full_20261217_1146
CONFIG=$REPO/llamafactory_runs/$RUN/sft.yaml
LOG=$REPO/llamafactory_runs/$RUN/train.log

cd "$REPO"
FORCE_TORCHRUN=1 llamafactory-cli train "$CONFIG"
