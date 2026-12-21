#!/bin/bash
set -euo pipefail
exec python3 -B /tests/verify.py /tmp/labatlas-trial/export/result.json /logs/verifier
