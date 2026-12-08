"""Menaruh akar repo di sys.path agar `pytest` dapat mengimpor paket `src` dari folder mana pun."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
