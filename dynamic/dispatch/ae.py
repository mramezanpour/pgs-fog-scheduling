from artifact import RequestScheduler,InstanceLoadControlStrategy,get_instance_load
from types import SimpleNamespace as NS
def dispatch(e):
    s=RequestScheduler();s.num_instance=e.S;s.instance_info={};s.session_instance={};s.num_first_turn_request=0;s.instance_num_request=[0]*e.S
    cfg=InstanceLoadControlStrategy('consumed_speed',False,0)
    def refresh(x):
        x.instance_load_dispatch=get_instance_load(x,cfg,key='dispatch',dispatch_strategy='load')
    for j in range(e.S):
        w=[r[1] for r in e.pending[j]+e.wait[j]]+[r[0] for r in e.held[j]]
        used=e.kv(j);cap=int(e.M[j])
        x=NS(instance_id=j,num_total_gpu_block=cap,num_used_gpu_block=used,num_watermark_block=0,num_free_gpu_block=cap-used,num_available_gpu_block=cap-used,num_waiting_request=len(w),num_running_request=len(e.active[j]),num_killed_request=0,num_block_first_waiting_request=w[0] if w else 0,waiting_time_first_waiting_request=0,num_block_all_waiting_request=sum(w),num_priority_request=0,step_id=e.t)
        refresh(x);s.instance_info[j]=x
    out=[]
    for rid,p,_ in e.view:
        j=s.dispatch_load(str(rid),0)
        out.append(j);x=s.instance_info[j];x.num_waiting_request+=1;x.num_block_all_waiting_request+=p;refresh(x)
    return out
