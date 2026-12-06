"""
Pytest configuration file.

This file ensures that the src/ directory is on PYTHONPATH
so that tests can import faceid_rgbd without special environment setup.
"""

import sys
from pathlib import Path

# Add src/ to Python path so tests can import faceid_rgbd
project_root = Path(__file__).resolve().parents[1]
src_path = project_root / "src"

if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))
