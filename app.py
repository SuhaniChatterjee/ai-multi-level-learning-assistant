"""HuggingFace Spaces entrypoint.

Spaces runs ``app.py`` at the repository root by default. The real interface
lives in ``frontend/app.py``; this module just makes it importable from the root
and executes it, so there is a single UI implementation.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "frontend" / "app.py"), run_name="__main__")
