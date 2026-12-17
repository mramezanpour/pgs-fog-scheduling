import ast,subprocess,sys
from pathlib import Path
commit='92f6f9d5cbd6eb4f7a6692789042cc21c29b1a03'
def read(p):
 return subprocess.check_output(['git','-C',sys.argv[1],'show',commit+':vllm/'+p+'.py']).decode()
def pick(text,names):
 return '\n'.join('\n'.join(text.splitlines()[n.lineno-1:n.end_lineno]) for n in ast.parse(text).body if getattr(n,'name','') in names)
src=read('core/request_scheduler')
parts=[n for n in ast.parse(src).body if getattr(n,'name','')=='RequestScheduler'][0].body
code="""# Extracted from Llumnix osdi24ae, Apache-2.0. Runtime and constructor
# replaced by the PGS adapter. Original normal-priority decision routines.
from __future__ import annotations
import functools
import numpy as np
"""+pick(read('instance_info'),['InstanceLoadControlStrategy','InstanceLoadInfo','get_instance_load'])+'\nclass RequestScheduler:\n'
for n in parts:
 if getattr(n,'name','') in ('dispatch_load','_sort_instance_info_by_load'):
    code+='\n'.join(src.splitlines()[n.lineno-1:n.end_lineno])+'\n'
Path('artifact.py').write_text(code)
