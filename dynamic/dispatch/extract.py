import ast,pathlib,sys
base=pathlib.Path(sys.argv[1])/'llumnix'
def get(file,name,method=None):
 s=(base/(file+'.py')).read_text()
 obj=next(n for n in ast.parse(s).body if getattr(n,'name','')==name)
 if method:obj=next(n for n in obj.body if getattr(n,'name','')==method)
 return '\n'.join(s.splitlines()[obj.lineno-1:obj.end_lineno])
header='\n'.join((base/'load_computation.py').read_text().splitlines()[:12])
code=header+"""
# Modified for standalone use. Original bodies retained for the load,
# filter, sort and selection routines. Runtime dependencies replaced by shims.
# AlibabaPAI/llumnix commit 3fb6c0376b3b186a73f722abda8c410653d49d8e
from __future__ import annotations
import random,logging
from types import SimpleNamespace as NS
import numpy as np
logger=logging.getLogger(__name__)
llumnix_envs=NS(REMAININGSTEPS_BUSY_THRESHOLD=0.)
BaseLoad=DispatchFilter=object
class DummyLoad:pass
INSTANCE_TYPE_TO_METRIC_FIELD={'neutral':'name'}
""" +get('load_computation','RemainingStepsLoad')+'\n'+get('instance_info','sort_instance_infos')+'\n'+get('global_scheduler/dispatch_filter','MetricBasedFilter')+"""
class Load:
    topk_random_dispatch=1
    dispatch_load_metric_config=NS(name='metric')
"""+get('global_scheduler/dispatch_policy','DispatchPolicy','random_choice_from_top_k')+'\n'+get('global_scheduler/dispatch_policy','Load','select')+'\n'
pathlib.Path('upstream.py').write_text(code)
