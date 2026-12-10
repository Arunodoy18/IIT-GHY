#!/usr/bin/env bash
# Download the public datasets used by the paper into ./data
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [ ! -d data/balabit ]; then
  echo "Downloading Balabit Mouse Dynamics Challenge..."
  git clone --depth 1 https://github.com/balabit/Mouse-Dynamics-Challenge.git data/balabit
else
  echo "data/balabit already present"
fi

# SapiMouse (Antal et al., 2021) is added in a later step.
