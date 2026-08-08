"""Make the repository root importable so `pytest` works without installing.

Running `python -m pytest` adds the working directory to sys.path, but the bare
`pytest` console script does not. This keeps both invocations working.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
