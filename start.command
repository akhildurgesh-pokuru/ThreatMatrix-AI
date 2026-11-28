#!/bin/bash
# Double-click on macOS to start SafeURL-AI on this computer. Press Ctrl+C in this window to stop.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "The Python environment is missing. Set it up first (see docs/DEPLOYMENT_GUIDE.md)."
  read -r -p "Press Return to close."
  exit 1
fi
.venv/bin/python -m scripts.start "$@"
status=$?
[ $status -ne 0 ] && read -r -p "Press Return to close."
exit $status
