"""
DiaPredict-X: Vercel Serverless Function Entry Point
Module: api/index.py

Exposes the unified FastAPI application for Vercel Serverless Python runtime.
"""
import os
import sys

# Ensure repository root directory is present in sys.path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.main import app

# Vercel looks for 'app' or 'handler'
handler = app

