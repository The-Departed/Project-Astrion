"""
Central runtime configuration.

Secrets are never stored in the source tree. They come from environment
variables, or from a local `.env` file in the project root (git-ignored).
Copy `.env.example` to `.env` and fill in your own values.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")  # real environment variables win over .env
except ImportError:
    pass

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
