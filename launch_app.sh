#!/usr/bin/env bash
# Launch the interactive Bayesian-optimisation dashboard (macOS and Linux).
#
#   ./launch_app.sh                     # http://localhost:8050, opens in the default browser
#   ./launch_app.sh --port 8060         # any option of `python -m bo.app` is passed through
#   ./launch_app.sh --host 0.0.0.0      # reachable from other machines
#
# Uses the conda environment named in $TWINLITHO_ENV (default: twinlitho) if it exists,
# otherwise the python already on the PATH. Stop the dashboard with Ctrl+C.
set -e

cd "$(dirname "$0")/code"

ENV_NAME="${TWINLITHO_ENV:-twinlitho}"
if command -v conda >/dev/null 2>&1 && conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_NAME"
fi

PYTHON="$(command -v python || command -v python3)"
echo "Python: $PYTHON"
exec "$PYTHON" -m bo.app --open "$@"
