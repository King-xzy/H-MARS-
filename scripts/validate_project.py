"""Run final H-MARS project validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hmars.monitoring import FinalValidator


def main() -> None:
    """Run final validation and print summary."""

    result = FinalValidator().run_validation(run_workflow=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
