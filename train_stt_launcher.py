#!/usr/bin/env python
"""Direct training launcher for STT model."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.speech.stt.train_stt import train, build_arg_parser

if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train(args)
