"""Offline result verification in a separate process."""
from pathlib import Path
import subprocess
import sys
if __name__=='__main__':
    directory=Path(__file__).resolve().parent
    cmd=[sys.executable,'-c',"import run_experiments as v; v.MODE='verify'; v.main()"]
    result=subprocess.run(cmd,cwd=directory,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(result.stdout)
    result.check_returncode()
