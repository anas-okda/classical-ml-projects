import runpy
import sys

script = "model/model-nyc-taxi-trip-duration.py"
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
