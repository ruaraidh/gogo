"""Execute an example notebook in place and regenerate its page: `python tools/run_notebook.py formation_demo` (name without extension).
Outputs are stored in the notebook, the page `docs/examples/<name>.md` and its figures `docs/img/<name>_NN.png` are made by `examples/nb2md.py`."""
import subprocess, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

PREFIX = {"apophis_cubesat_demo": "apc", "apophis_flyby_demo": "apo", "asteroid_demo": "ast", "earth_orbiter_demo": "eo", "flyby_demo": "fl", "formation_demo": "fm", "knowledge_evolution_demo": "ke",
          "manoeuvre_and_process_noise_demo": "mn", "missing_passes_and_sweeps_demo": "mp", "nuisance_parameters_demo": "nu", "schedule_optimization_demo": "so"}
root = Path(__file__).resolve().parents[1]
name = sys.argv[1]
path = root / "examples" / f"{name}.ipynb"
nb = nbformat.read(path, as_version=4)
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(root / "examples")}}).execute()
nbformat.write(nb, path)
subprocess.run([sys.executable, str(root / "examples" / "nb2md.py"), str(path), str(root / "docs" / "examples" / f"{name}.md"), str(root / "docs" / "img"), PREFIX[name], name], check=True)
