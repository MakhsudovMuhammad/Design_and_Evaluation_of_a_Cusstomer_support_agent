import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

TAU2_BENCH_PATH = Path(os.environ.get("TAU3_BENCH_PATH", str(Path.home() / "tau3-bench")))
sys.path.insert(0, str(TAU2_BENCH_PATH / "src"))
