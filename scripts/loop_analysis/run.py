"""SIMP structural loop analysis without continuation."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.loop_analysis_runner import main
if __name__=='__main__':raise SystemExit(main())
