"""
DO NOT MODIFY.
Wraps the Q1 utility to load maps cleanly.
"""
import sys
from pathlib import Path

# Add the project root to sys.path to avoid module name collisions
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from q1.utils import load_scenario

__all__ = ["load_scenario"]