"""Dedicated single-engine TP2 cases. The client and all Workers must agree."""
import os
import secrets

from .service_control import Controller
from .service_replicas import require, launch


def q4_tp():
    return os.environ.get('DCAT_DEDICATED_DP') == 'isolated-q4-1x2'


def trial_capacity(q4):
    """The multi-request V1 extension is restricted to the explicit multi-request fixtures."""
    if os.environ.get('DCAT_DEDICATED_TASK') in ('v41-batched-queries','v41-batched-shared','v41-batched-routed'):
        require(not q4 and os.environ.get('DCAT_DEDICATED_DP')=='isolated-v41-1x2','BATCH_TOPOLOGY')
        return 8
    return 8 if q4 else 1


def single_api_arg(args):
    # ServeSubcommand.cmd resets a single API count to None before run_server.
    # This only checks consistency. The count comes from the live client and
    # registrations; neither TP nor the number of engines gives an API count.
    declared = getattr(args,'api_server_count',None)
    return declared is None or (type(declared) is int and declared == 1)


def frontend(engine, args):
    q4 = q4_tp()
    pc = engine.vllm_config.parallel_config
    client = engine.engine_core
    require(pc.data_parallel_size == pc.pipeline_parallel_size == 1
            and pc.tensor_parallel_size == 2 and pc.enable_expert_parallel is (not q4)
            and not pc.data_parallel_external_lb and not pc.data_parallel_hybrid_lb
            and type(client.client_count) is int and client.client_count == 1
            and type(client.client_index) is int and client.client_index == 0
            and tuple(client.engine_ranks_managed) == (0,)
            and tuple(client.core_engines) == (b'\x00\x00',)
            and callable(getattr(client,'call_utility_all_async',None))
            and single_api_arg(args)
            and args.port == (19729 if q4 else 19731), 'SINGLE_ENGINE')
    return dict(profile='q4' if q4 else 'v41',run=launch(),port=args.port,engines=(0,),api_count=client.client_count,
                api_index=client.client_index,width=2,client=type(client).__name__)


class SingleDiscovery(Controller):
    def __init__(self, engine, args):
        super().__init__(engine)
        self.front = frontend(engine,args)
        self.service = self.front['run']
        self.args,self.client = args,engine.engine_core
        self.api_pid,self.api_boot = os.getpid(),secrets.token_hex(16)

    async def start(self):
        await super().start()
        self.groups = {0:list(self.members)}
        q4 = q4_tp()
        require(self.members==(0,1) and self.front == frontend(self.engine,self.args)
                and all(x['profile']==('q4-tp2' if q4 else 'v41-tp2-ep2')
                        and x['capacity']==trial_capacity(q4) and x['prefix'] is q4
                        and x['async_scheduling'] is q4 and x['ep']==(None if q4 else [0,1])
                        and x['runtime']['runner']==('v2' if q4 else 'v1') and x['runtime']['dp']==1
                        and x['plugin'] is x['measure'] is False for x in self.identity),
                'SINGLE_LAYOUT_DRIFT')

    def census(self,view):
        require(view['identity']==self.identity and view['api_boot']==self.api_boot
                and view['api_pid']==self.api_pid and view['phase']=='startup'
                and view['members']==[0,1] and view['tp_groups']=={'0':[0,1]}
                and view['frontend']['run']==self.service,'SINGLE_CENSUS')
        return dict(run=self.service,profile=self.front['profile'],width=2,apis=[0],api_count=1,
                    api_roster={0:dict(boot=self.api_boot,pid=self.api_pid)},
                    tp=self.groups,ep=self.identity[0]['ep'],prefix=self.prefix,
                    async_scheduling=self.identity[0]['async_scheduling'],development_only=True,qualification_granted=False)


def worker_group(worker, identity, pc, world, tp, dp, ep):
    from fault_injection.b3.service_profiles import group_members
    rank=int(worker.rank)
    members=group_members(tp,rank,2)
    q4=q4_tp()
    require(pc.data_parallel_size==1 and pc.tensor_parallel_size==2 and pc.enable_expert_parallel is (not q4)
            and members==identity['tp']==group_members(world,rank,2)==[0,1]
            and ((ep is None and identity['ep'] is None) if q4 else
                 group_members(ep,rank,2)==identity['ep']==members)
            and group_members(dp,rank,1)==[rank], 'SINGLE_GROUP_DRIFT')
    return dict(rank=rank,world=members,run=launch(),engine=0)


STACK = {
    "v1/engine/core.py": "458fd729771681b124d3a4d5b1c575f689bf789a5e0c8cc9f5c524eb6ec84f87",
    "v1/engine/core_client.py": "386b528a69029507f80a2df4d6df2a4fa6ba2ba811501dc3449ceea58b5cd90a",
    "v1/core/sched/scheduler.py": "d9a39870286c424cef2fc0730e24092ee3df67e848608e2278944846bab804ae",
    "v1/core/block_pool.py": "6d1e0d89b43e3b2ae396906b9c2f0551dbe192b60d05f8c1ca2d93a91bbbeea3",
    "v1/core/kv_cache_coordinator.py": "efd7193391197c555ebc0c8f2b593a6c4cb5b7da2978cd57414c0b71170f5971",
    "v1/core/encoder_cache_manager.py": "7ac571f00af4fb2ac7f0ef1206ca5c380043676adefd0cff242dd7142806dbc3",
    "config/parallel.py": "e8dcfb67c1ace957dcc7e12569ee62eb0f983aec3901fdef27c13014cea4b760",
    "v1/engine/async_llm.py": "3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c"
}
