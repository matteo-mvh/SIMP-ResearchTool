"""Control Center entry point for independent equilibrium grid analysis."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.equilibrium_grid_runner import main
if __name__=='__main__': raise SystemExit(main())
