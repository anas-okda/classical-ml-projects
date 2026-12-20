import runpy
from pathlib import Path

# Get project root directory
BASE_DIR = Path(__file__).resolve().parent

# Model script path
model_path = BASE_DIR / "model" / "Credit Card Fraud Detection model.py"

# Execute model script
runpy.run_path(str(model_path), run_name="__main__")
