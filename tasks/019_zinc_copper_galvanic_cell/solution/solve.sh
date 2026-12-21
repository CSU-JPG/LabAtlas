#!/bin/bash
set -euo pipefail
exec python3 -B -u "$(dirname -- "$0")/replay.py"
