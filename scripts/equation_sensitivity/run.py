"""Discoverable SIMP equation sensitivity job."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.equation_sensitivity_runner import run
from app.core.control import run_cli
if __name__=='__main__':raise SystemExit(run_cli(run))
