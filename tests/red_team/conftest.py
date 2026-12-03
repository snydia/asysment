"""Pytest path setup for the Milestone 5 red-team suite."""

import os
import sys

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)
