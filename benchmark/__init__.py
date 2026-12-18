"""Common benchmark: every method on every dataset, one split (70/20/10 in time order), one scoring rule."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the papers' own code is reused as is
for _p in ("src", "papers/ciaramella_2022", "papers/szilagyi_2024", "papers/durmaz_2023"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))
