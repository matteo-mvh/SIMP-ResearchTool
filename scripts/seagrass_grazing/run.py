"""Different grazing formulations: shared seagrass analysis engine."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from app.core.control import run_cli
from scripts.seagrass_runner import run
if __name__=="__main__":raise SystemExit(run_cli(lambda values,ctx:run("seagrass_grazing",values,ctx)))
