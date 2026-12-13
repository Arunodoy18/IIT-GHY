#!/usr/bin/env bash
# Download the public datasets used by the paper into ./data
#   bash scripts/download_data.sh            both datasets
#   bash scripts/download_data.sh balabit    Balabit only
#   bash scripts/download_data.sh dfl        DFL only (about 890 MB, 21 zip files)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

if [ "${1:-all}" = "dfl" ]; then
  mkdir -p data/dfl
  for i in $(seq 1 21); do
    if [ ! -f "data/dfl/User$i.zip" ]; then
      echo "DFL user $i of 21"
      curl -fsSL --retry 3 -o "data/dfl/User$i.zip.part" "https://www.ms.sapientia.ro/~manyi/DFL/User$i.zip"
      mv "data/dfl/User$i.zip.part" "data/dfl/User$i.zip"
    fi
  done
  exit 0
fi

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
