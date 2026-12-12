#!/usr/bin/env bash
# Download the public datasets used by the paper into ./data
#   bash scripts/download_data.sh            both datasets
#   bash scripts/download_data.sh balabit    Balabit only
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [ ! -d data/balabit ]; then
  echo "Downloading Balabit Mouse Dynamics Challenge..."
  git clone --depth 1 https://github.com/balabit/Mouse-Dynamics-Challenge.git data/balabit
else
  echo "data/balabit already present"
fi

if [ "${1:-all}" = "balabit" ]; then exit 0; fi

# SapiMouse raw logs (Antal et al., 2021). The GitHub repo only has preprocessed |dx|,|dy|
# blocks; the raw per-event logs are on the authors' university page.
if [ ! -d data/sapimouse ]; then
  echo "Downloading SapiMouse raw data..."
  curl -fSL -o data/sapimouse.zip https://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip
  unzip -q data/sapimouse.zip -d data/      # creates data/sapimouse/userN/*.csv
  rm data/sapimouse.zip
else
  echo "data/sapimouse already present"
fi
