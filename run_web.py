"""Launcher for the web page: python run_web.py [--db FILE] [--port N] [--model base] [--no-speech]   (see src/fintalk/web.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from fintalk.web import main

if __name__ == "__main__":
    sys.exit(main())
