import sys
from pathlib import Path

# Allow `from helpers import make_hand` in test modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
