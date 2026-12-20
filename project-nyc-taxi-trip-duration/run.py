import runpy
import sys

sys.argv = ["model.py"] + sys.argv[1:]
runpy.run_path("model.py", run_name="__main__")
