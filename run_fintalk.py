"""Launcher: python run_fintalk.py [--db FILE] [--today YYYY-MM-DD] ["utterance" ...]   (see src/fintalk/__main__.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from fintalk.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
