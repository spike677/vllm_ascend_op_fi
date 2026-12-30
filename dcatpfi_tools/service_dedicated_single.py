"""Dedicated single-engine TP2 cases. The client and all Workers must agree."""
import os
from fault_injection.b3.bindings.config import settings
from fault_injection.b3.bindings.topology import pcp_declared
import secrets

from .service_control import Controller
from fault_injection.b3.service_v41_stack import CORE_032 as STACK
from .service_replicas import require, launch


def q4_tp():
    if settings():
        from fault_injection.b3.service_model_manifest import service
        from fault_injection.b3.bindings.adapters import probe
        return probe(service().release.native_document).cache == 'separate'
    return os.environ.get('DCAT_DEDICATED_DP') == 'isolated-q4-1x2'


def ep_enabled(flag, separate):
    require(type(flag) is bool and (settings() or flag is (not separate)),
            'SINGLE_EP_MODE')
    return flag


def trial_capacity(q4):
    """The multi-request V1 extension is restricted to the explicit multi-request fixtures."""
    from .service_dedicated_worker import replay
    if replay() in ('v41-batched-queries','v41-batched-shared','v41-batched-routed'):
        require(not q4 and os.environ.get('DCAT_DEDICATED_DP')=='isolated-v41-1x2','BATCH_TOPOLOGY')
        return 8
    return 8 if q4 else 1


def single_api_arg(args):
    # ServeSubcommand.cmd resets a single API count to None before run_server.
    # This only checks consistency. The count comes from the live client and
    # registrations; neither TP nor the number of engines gives an API count.
    declared = getattr(args,'api_server_count',None)
    return declared is None or (type(declared) is int and (1 <= declared if settings() else declared == 1))


def frontend(engine, args):
    q4 = q4_tp()
    pc = engine.vllm_config.parallel_config
    client = engine.engine_core
    enabled = ep_enabled(pc.enable_expert_parallel, q4)
    require(pc.data_parallel_size == pc.pipeline_parallel_size == 1
            and (pc.tensor_parallel_size>0 if settings() else pc.tensor_parallel_size==2) and getattr(args, 'enable_expert_parallel', enabled) is enabled
            and not pc.data_parallel_external_lb and not pc.data_parallel_hybrid_lb
            and type(client.client_count) is int and (1 <= client.client_count if settings() else client.client_count == 1)
            and getattr(args,'api_server_count',None) in (None,client.client_count)
            and type(client.client_index) is int and client.client_index == 0
            and tuple(client.engine_ranks_managed) == (0,)
            and tuple(client.core_engines) == (b'\x00\x00',)
            and callable(getattr(client,'call_utility_all_async',None))
            and single_api_arg(args)
            and type(args.port) is int and 0 < args.port < 65536, 'SINGLE_ENGINE')
    return dict(profile='q4' if q4 else 'v41',run=launch(),port=args.port,engines=(0,),api_count=client.client_count,
                api_index=client.client_index,width=pc.tensor_parallel_size*getattr(pc,'prefill_context_parallel_size',1),client=type(client).__name__)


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
        ep = self.engine.vllm_config.parallel_config.enable_expert_parallel
        if settings():
            from fault_injection.b3.bindings.adapters import probe
            from fault_injection.b3.service_model_manifest import service
            profile = probe(service().release.native_document).tp_profile
            runners = ('v1', 'v2')
        else:
            profile = 'q4-tp2' if q4 else 'v41-tp2-ep2'
            runners = ('v2' if q4 else 'v1',)
        require(len(self.members)==self.front['width'] and self.front == frontend(self.engine,self.args)
                and all(x['profile']==profile
                        and (x['capacity']>0 if settings() else x['capacity']==trial_capacity(q4) and
                             x['prefix'] is q4 and x['async_scheduling'] is q4) and x['ep']==(list(self.members) if ep else None)
                        and x['runtime']['runner'] in runners and x['runtime']['dp']==1
                        and x['plugin'] is x['measure'] is False for x in self.identity),
                'SINGLE_LAYOUT_DRIFT')

    def census(self,view):
        require(view['identity']==self.identity and view['api_boot']==self.api_boot
                and view['api_pid']==self.api_pid and view['phase']=='startup'
                and view['members']==list(self.members) and view['tp_groups']=={'0':list(self.members)}
                and view['frontend']['run']==self.service,'SINGLE_CENSUS')
        return dict(run=self.service,profile=self.front['profile'],width=len(self.members),apis=[0],api_count=self.front['api_count'],
                    api_roster={0:dict(boot=self.api_boot,pid=self.api_pid)},
                    tp=self.groups,ep=self.identity[0]['ep'],prefix=self.prefix,
                    async_scheduling=self.identity[0]['async_scheduling'],development_only=True,qualification_granted=False)


def worker_group(worker, identity, pc, world, tp, dp, ep):
    from fault_injection.b3.service_profiles import group_members
    rank=int(worker.rank)
    if pcp_declared():
        from vllm.distributed.parallel_state import get_pcp_group
        width=pc.prefill_context_parallel_size
        members=group_members(get_pcp_group(),rank,width)
        require(identity['pcp_group']==members==group_members(world,rank,width)
                and group_members(tp,rank,1)==identity['tp']==[rank] and ep is None
                and group_members(dp,rank,1)==[rank], 'PCP_GROUP_DRIFT')
        return dict(rank=rank,world=members,run=launch(),engine=0)
    members=group_members(tp,rank,2)
    q4=q4_tp()
    enabled = ep_enabled(pc.enable_expert_parallel, q4)
    require(pc.data_parallel_size==1 and pc.tensor_parallel_size==2
            and members==identity['tp']==group_members(world,rank,2)==[0,1]
            and ((ep is None and identity['ep'] is None) if not enabled else
                 group_members(ep,rank,2)==identity['ep']==members)
            and group_members(dp,rank,1)==[rank], 'SINGLE_GROUP_DRIFT')
    return dict(rank=rank,world=members,run=launch(),engine=0)
