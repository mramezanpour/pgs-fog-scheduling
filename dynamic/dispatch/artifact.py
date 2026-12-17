# Extracted from Llumnix osdi24ae, Apache-2.0. Runtime and constructor
# replaced by the PGS adapter. Original normal-priority decision routines.
from __future__ import annotations
import functools
import numpy as np
class InstanceLoadControlStrategy:
    def __init__(self,
                 load_metric: str,
                 enable_load_control_prefill: bool,
                 prefill_SLO: float):
        self.load_metric = load_metric
        self.enable_load_control_prefill = enable_load_control_prefill
        self.prefill_SLO = prefill_SLO
class InstanceLoadInfo:
    def __init__(self, instance_info: InstanceInfo = None):
        self.num_total_gpu_block = instance_info.num_total_gpu_block
        self.num_watermark_block = instance_info.num_watermark_block
        self.num_used_gpu_block = instance_info.num_used_gpu_block
        self.num_free_gpu_block = instance_info.num_free_gpu_block
        self.num_available_gpu_block = instance_info.num_available_gpu_block

        self.num_waiting_request = instance_info.num_waiting_request
        self.num_running_request = instance_info.num_running_request
        self.num_killed_request = instance_info.num_killed_request


        self.num_block_first_waiting_request = instance_info.num_block_first_waiting_request
        self.waiting_time_first_waiting_request = instance_info.waiting_time_first_waiting_request
        self.num_block_all_waiting_request = instance_info.num_block_all_waiting_request
        self.prefill_alpha = 0.0
        # reserving blocks for high priority_blocks, set target 2k tokens load, block_size==16
        self.priority_reserved_blocks = self.num_total_gpu_block - 1600//16
        # logger.info(f"high priority reserved blocks:{self.priority_reserved_blocks}")
        # self.priority_alpha = 1.0 if instance_info.num_priority_request else 0.0
        self.num_priority_request = instance_info.num_priority_request

        self.instance_id = instance_info.instance_id
        self.step_id = instance_info.step_id

    def compute_instance_load(self, load_control_strategy: InstanceLoadControlStrategy) -> float:
        if load_control_strategy.load_metric == 'consumed_speed':
            if not load_control_strategy.enable_load_control_prefill:
                # import pdb; pdb.set_trace()
                # num_request = self.num_running_request + self.num_waiting_request
                # num_available_gpu_block = self.num_available_gpu_block - self.num_block_all_waiting_request
                num_request = self.num_running_request
                num_available_gpu_block = self.num_available_gpu_block
                if num_request == 0:
                    return -np.inf
                else:
                    return (num_available_gpu_block / num_request)*(-1)
            else:
                # import pdb; pdb.set_trace()
                num_request = self.num_running_request
                if self.num_waiting_request != 0:
                    num_request += 1
                # num_request = self.num_running_request + self.num_waiting_request
                self.prefill_beta = 0.0
                if self.waiting_time_first_waiting_request >= load_control_strategy.prefill_SLO * self.prefill_beta:
                    self.prefill_alpha = 1.0
                num_available_gpu_block = self.num_available_gpu_block - self.num_block_all_waiting_request
                # num_available_gpu_block = self.num_available_gpu_block - self.prefill_alpha * self.num_block_all_waiting_request
                # num_request += 7 * self.num_priority_request
                if self.num_priority_request:
                    # num_available_gpu_block -= 10 * num_request
                    num_available_gpu_block -= self.priority_reserved_blocks
                if num_request == 0:
                    return -np.inf
                else:
                    return (num_available_gpu_block / num_request)*(-1)
        elif load_control_strategy.load_metric == 'used_ratio':
            return self.num_used_gpu_block / self.num_total_gpu_block

    def compute_instance_load_dispatch(self, load_control_strategy: InstanceLoadControlStrategy, dispatch_strategy: str) -> float:
        if dispatch_strategy == 'block':
            return (self.num_used_gpu_block + self.num_block_all_waiting_request) / self.num_total_gpu_block
            # return (self.num_used_gpu_block) / self.num_total_gpu_block
        if load_control_strategy.load_metric == 'consumed_speed':
            num_request = self.num_running_request + self.num_waiting_request
            # num_request = self.num_running_request
            num_available_gpu_block = self.num_available_gpu_block - self.num_block_all_waiting_request
            # num_available_gpu_block = self.num_available_gpu_block
            if (self.num_priority_request == 0 and dispatch_strategy=='priority') \
                or (self.num_priority_request > 0 and dispatch_strategy!='priority'):
                num_available_gpu_block -= self.priority_reserved_blocks

            if num_request == 0:
                return -np.inf
            else:
                return (num_available_gpu_block / num_request)*(-1)
        elif load_control_strategy.load_metric == 'used_ratio':
            return (self.num_used_gpu_block + self.num_block_all_waiting_request) / self.num_total_gpu_block
            # return (self.num_used_gpu_block) / self.num_total_gpu_block

    def compute_instance_load_global_dispatch(self) -> float:
        return (self.num_used_gpu_block + self.num_block_all_waiting_request) / self.num_total_gpu_block
def get_instance_load(instance_info: InstanceInfo,
                      load_control_strategy: InstanceLoadControlStrategy,
                      key: str = 'migrate',
                      dispatch_strategy: str = None) -> float:
    instance_load_info = InstanceLoadInfo(instance_info)
    assert key in ['migrate', 'dispatch', 'global_dispatch']
    if key == 'migrate':
        instance_load = instance_load_info.compute_instance_load(load_control_strategy)
    elif key == 'dispatch':
        instance_load = instance_load_info.compute_instance_load_dispatch(load_control_strategy, dispatch_strategy)
        # print("compute_instance_load_dispatch")
    elif key == 'global_dispatch':
        instance_load = instance_load_info.compute_instance_load_global_dispatch()

    return instance_load
class RequestScheduler:
    def dispatch_load(self, session_id: str, priority_type: int) -> int:
        if session_id not in self.session_instance:
            # dispatch request according to the instance load metric
            if len(self.instance_info) < self.num_instance:
                instance_id = self.instance_ptr
                self.instance_ptr = (self.instance_ptr + 1) % self.num_instance
            else:
                self._sort_instance_info_by_load(descending=False, key='dispatch')
                instance_id = self.sorted_instance_infos[0].instance_id
                if priority_type == 1:
                    minn_load = 10000
                    for instance_info in self.sorted_instance_infos:
                        load = get_instance_load(instance_info, self.load_control_strategy, key='dispatch', dispatch_strategy='priority')
                        if load < minn_load:
                            minn_load=load
                            instance_id = instance_info.instance_id

            # logger.info(f"{priority_type} dispatch to {instance_id}")
            self.session_instance[session_id] = instance_id
            self.num_first_turn_request += 1
        else:
            instance_id = self.session_instance[session_id]
            self.num_nonfirst_turn_request += 1
        self.instance_num_request[instance_id] += 1

        return instance_id
    def _sort_instance_info_by_load(self, 
                                    descending: bool = True, 
                                    key: str = 'migrate') -> None:
        assert key in ['migrate', 'dispatch', 'global_dispatch']

        instance_infos: List[InstanceInfo] = []
        for instance_id in range(self.num_instance):
            if instance_id in self.instance_info:
                instance_infos.append(self.instance_info[instance_id])

        def cmp_instance_load(a: InstanceInfo, b: InstanceInfo):
            if key == 'migrate':
                a_load = a.instance_load
                b_load = b.instance_load
            elif key in ['dispatch', 'global_dispatch']:
                a_load = a.instance_load_dispatch
                b_load = b.instance_load_dispatch
            # if a.num_killed_request != b.num_killed_request:
            #     return b.num_killed_request - a.num_killed_request
            return b_load - a_load

        cmp_key_func = functools.cmp_to_key(cmp_instance_load)
        self.sorted_instance_infos = sorted(instance_infos, key=cmp_key_func)
        if not descending:
            self.sorted_instance_infos.reverse()
