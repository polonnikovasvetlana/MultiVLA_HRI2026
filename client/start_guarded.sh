#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
exec "${MULTIVLA_CLIENT_PYTHON:-$HOME/venvs/lerobot/bin/python}" -B -m client.cli   --policy-mode guarded --config "$project_root/client/configs/guarded.json" "$@"
