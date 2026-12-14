"""Put the shared library and every month folder on the import path.

Month scripts live in their own folders and still import quantizer, arrays,
and one another.  Each script inserts the parent of its folder, then imports
this module, before any of those local imports.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MONTHS = {
    "2026-11": ROOT / "2026-11",
    "2026-12_2027-01": ROOT / "2026-12_2027-01",
    "2027-02": ROOT / "2027-02",
    "2027-03": ROOT / "2027-03",
    "2027-04": ROOT / "2027-04",
    "2027-05_upgrades": ROOT / "2027-05_upgrades",
    "2027-06_ieee_submission": ROOT / "2027-06_ieee_submission",
    "预备": ROOT / "预备",
}


def install() -> None:
    for folder in (ROOT, *MONTHS.values()):
        entry = str(folder)
        if entry not in sys.path:
            sys.path.insert(0, entry)


install()
