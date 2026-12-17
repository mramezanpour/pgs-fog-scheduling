# Copyright (c) 2024, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

# http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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
class RemainingStepsLoad(BaseLoad):
    BUSY_THRESHOLD = float(llumnix_envs.REMAININGSTEPS_BUSY_THRESHOLD)

    def __init__(self, remaining_steps: float = 0.0) -> None:
        self.remaining_steps = remaining_steps

    def is_busy(self) -> bool:
        return self.remaining_steps < RemainingStepsLoad.BUSY_THRESHOLD

    def __lt__(self, other: "RemainingStepsLoad") -> bool:
        if isinstance(other, DummyLoad):
            return False
        return self.remaining_steps >= other.remaining_steps

    def __repr__(self) -> str:
        return f"RemainingStepsLoad(remaining_steps={self.remaining_steps},is_busy={self.is_busy()})"

    @classmethod
    def compute_instance_load(cls, instance_info: 'InstanceInfo') -> "RemainingStepsLoad":
        if instance_info.enable_defrag:
            num_requests = instance_info.num_running_requests
            if instance_info.num_waiting_requests != 0:
                num_requests += 1
            num_available_gpu_blocks = instance_info.num_available_gpu_blocks - \
                instance_info.num_blocks_first_waiting_request
        else:
            num_requests = instance_info.num_running_requests + instance_info.num_waiting_requests
            num_available_gpu_blocks = instance_info.num_available_gpu_blocks - instance_info.num_blocks_all_waiting_requests

        if num_requests == 0:
            return RemainingStepsLoad(np.inf)
        return RemainingStepsLoad(num_available_gpu_blocks / num_requests)
def sort_instance_infos(available_instance_infos: Iterable[InstanceInfo],
                        key_attr: str,
                        descending: bool = False) -> List[InstanceInfo]:
    return sorted(
        available_instance_infos,
        key=lambda instance_info: (
            getattr(instance_info, key_attr),
            instance_info.instance_id
        ),
        reverse=descending
    )
class MetricBasedFilter(DispatchFilter):
    def __init__(self, metric: str):
        self.metric = metric

    def filter(self,
               instance_infos: Dict[str, InstanceInfo],
               instance_num_requests: Dict[str, int]
               ) -> Tuple[Dict[str, InstanceInfo], Dict[str, int]]:
        available_instance_infos, available_instance_num_requests = {}, {}
        for ins_info, ins_num_requests in zip(instance_infos.values(), instance_num_requests.values()):
            if not getattr(ins_info, self.metric).is_busy():
                available_instance_infos[ins_info.instance_id] = ins_info
                available_instance_num_requests[ins_info.instance_id] = ins_num_requests
        return available_instance_infos, available_instance_num_requests
class Load:
    topk_random_dispatch=1
    dispatch_load_metric_config=NS(name='metric')
    def random_choice_from_top_k(self, sorted_instance_infos: List[InstanceInfo]):
        k = min(self.topk_random_dispatch, len(sorted_instance_infos))
        top_k_instance_infos = sorted_instance_infos[:k]
        return random.choice(top_k_instance_infos)
    def select(self,
                 instance_type: InstanceType,
                 instance_num_requests: Dict[str, int],
                 available_instance_infos: Dict[str, InstanceInfo],
                 dispatch_context: Dict,
                 ) -> str:
        dispatch_load_metric=getattr(self.dispatch_load_metric_config, INSTANCE_TYPE_TO_METRIC_FIELD[instance_type])
        sorted_instance_infos = sort_instance_infos(available_instance_infos.values(), dispatch_load_metric)
        instance_info_chosen = self.random_choice_from_top_k(sorted_instance_infos)
        instance_id = instance_info_chosen.instance_id
        logger.info("dispatch request to {}, load: {}".format(instance_id, getattr(instance_info_chosen, dispatch_load_metric)))
        return instance_id
