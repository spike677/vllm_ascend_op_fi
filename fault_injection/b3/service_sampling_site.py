"""Read the registered sampler, its algorithm and replicated ownership before attaching."""
import sys

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_catalogue import CONTRACTS, SAMPLING, SAMPLING_NAME, model_contract
from .service_profiles import Q4, V41
from .service_qsa_input import observe_source
from .service_text import _method, _call

SOURCES = {
    "q4": {
        "vllm.v1.worker.gpu.sample.sampler": "984b334c4d996550481d9bae4d9ccd57b3c208ad3fe1579d9c9f794e0be58b40",
        "vllm_ascend.triton_kernel_overrides": "1c7f4f935a1883dcee9b806c00f3e4bf31a9617e67d4e82b2f06a54cf2d40c3e",
        "vllm_ascend.ops.triton.sample.categorical_sample": "bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a",
        "vllm.triton_utils.dispatcher": "b7827576f02fba67c55fc99cd72f69825c2b20ea5136cb5f87c2136f319fa185",
    },
    "v41": {
        "vllm_ascend.worker.v1.model_runner": "9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6",
        "vllm.v1.sample.sampler": "a67286eb78aac98185b6922ac33d8c754ca5ff9788d893965ba52f2b5a0e18d1",
        "vllm_ascend.sample.sampler": "9a571abd9ee3e9203e0487c32f8d270591a0631226c3fa83d69fef86b426edd4"
    }
}
CDF_SITE = 'sampler.categorical_sample'
EXP_SITE = 'sampler.exponential_noise'


def _runner_sample(runner, expected, measure):
    if not measure:
        _method(runner,'sample',expected)
        return runner.sample
    # Only the official measurement adapter can stand between the lifecycle
    # and the real method. Check its function object, captured reader and owner.
    from .service_logits import LogitTap
    wrapper=runner.sample
    code=getattr(wrapper,'__code__',None)
    require(code is not None and code.co_name=='observe_sample'
            and any(code is c for c in LogitTap.__init__.__code__.co_consts),
            'SAMPLER_MEASURE_WRAPPER')
    cells=dict(zip(code.co_freevars,(v.cell_contents for v in wrapper.__closure__),strict=True))
    target=cells.get('sample')
    require(type(cells.get('self')) is LogitTap and cells['self'].valid is None
            and getattr(target,'__self__',None) is runner
            and getattr(target,'__func__',None) is expected,'SAMPLER_MEASURE_OWNER')
    return target


def categorical_binding(api, cat, dispatcher=None, registry=None):
    """Verify both the direct 0.32 assignment and the later override registry."""
    import inspect
    kernel = api.gumbel_sample
    function = cat.categorical_sample
    require(callable(function), 'SAMPLER_CDF_FUNCTION')
    if kernel is function:
        kind = 'categorical'
        def reader():
            return cat.categorical_sample
    else:
        path = 'vllm.v1.worker.gpu.sample.gumbel.gumbel_sample'
        require(dispatcher is not None and registry is not None
                and type(kernel) is dispatcher.KernelOverride and kernel._impl is function
                and cat._categorical_sample_main is function
                and registry.TRITON_KERNEL_OVERRIDES[path] is function
                and dispatcher._registry[path][1] is function, 'SAMPLER_CDF_OVERRIDE')
        kind = 'kernel_override'
        def reader():
            return kernel._impl if cat.categorical_sample is function else None
    names = ('logits','expanded_idx_mapping','temperature','seed','pos')
    sig = inspect.signature(function)
    require(tuple(sig.parameters)[:5] == names, 'SAMPLER_CDF_SIGNATURE')
    options = dict(apply_temperature=False, is_drafting=False)
    if 'use_fp64' in sig.parameters:
        options['use_fp64'] = False
    sig.bind(None, None, None, None, None, **options)
    return kind, function, reader


_CDF = 'vllm_ascend.ops.triton.sample.categorical_sample'
_DIRECT = 'vllm_ascend.ops.triton.v2.sample.categorical_sample'


def categorical_module(api):
    # Both files can be imported. Resolve the very object read at the call site.
    kernel = api.gumbel_sample
    matches = [module for name in (_CDF, _DIRECT)
               if (module := sys.modules.get(name)) is not None and
               callable(getattr(module, 'categorical_sample', None)) and
               (module.categorical_sample is kernel or
                module.categorical_sample is getattr(kernel, '_impl', None))]
    require(len(matches) == 1, 'SAMPLER_CDF_OWNER')
    return matches[0]


def random_signature(reader):
    import inspect
    args = ('processed_logits','expanded_idx_mapping','idx_mapping_np','pos','top_k','top_p')
    if 'has_topp_only_rows' in inspect.signature(reader).parameters:
        args += ('has_topp_only_rows',)
    _call(reader, *args, 'use_fused_sampler')


def inspect_reader(runner, model, *, measure=False):
    s=runner.sampler
    from .bindings.adapters import sampling_key
    if model == sampling_key('categorical'):
        api=sys.modules['vllm.v1.worker.gpu.sample.sampler']
        cat=categorical_module(api)
        dispatcher=sys.modules.get('vllm.triton_utils.dispatcher')
        registry=sys.modules.get('vllm_ascend.triton_kernel_overrides')
        expected=sys.modules['vllm_ascend.worker.v2.model_runner'].NPUModelRunner
        from .service_qsa_replicas import runner_call
        reader=_runner_sample(runner,expected.sample,measure)
        runner_call(runner,reader,('hidden_states','input_batch'),'SAMPLER_CALL')
        _method(s,'sample',api.Sampler.sample)
        _method(s,'_sample_random',api.Sampler._sample_random)
        _call(s.sample,'logits','expanded_idx_mapping','idx_mapping','idx_mapping_np','pos',
              'input_ids','expanded_local_pos','seq_lens_upper_bound_np')
        random_signature(s._sample_random)
        require(type(s) is api.Sampler and s.trace_replay_state is None
                and runner.batch_sharder is None and not s.use_flashinfer and not s.use_xpu_sampler,
                'SAMPLER_CDF_ROUTE')
        _, function, reader = categorical_binding(api, cat, dispatcher, registry)
        return runner,api,function,reader
    api=sys.modules['vllm.v1.sample.sampler']
    ascend=sys.modules['vllm_ascend.sample.sampler']
    expected=sys.modules['vllm_ascend.worker.v1.model_runner'].NPUModelRunner
    _method(runner,'_sample',expected._sample)
    _method(s,'sample',api.Sampler.sample)
    top=s.topk_topp_sampler
    native=ascend.AscendTopKTopPSampler.forward_native
    _method(top,'forward_native',native)
    _call(s.sample,'logits','sampling_metadata','logprobs_mode_override')
    _call(top.forward_native,'logits','generators','k','p')
    _call(ascend.random_sample,'probs','generators')
    require(type(s) is ascend.AscendSampler and type(top) is ascend.AscendTopKTopPSampler
            and not ascend.envs.VLLM_BATCH_INVARIANT
            and api._SAMPLING_EPS==ascend._SAMPLING_EPS
            and native.__globals__.get('random_sample') is ascend.random_sample,
            'SAMPLER_EXP_ROUTE')
    return s,ascend,native,lambda:getattr(s.topk_topp_sampler.forward_native,'__func__',None)


def candidate(runner, identity):
    from vllm.distributed.parallel_state import get_tp_group
    from .service_sampling import Q4Sampling, V41Sampling
    profile=identify(runner)
    q4 = runner_api(runner) == 'v2'
    require(profile is not None and runner_api(runner) in ('v1','v2'), 'SAMPLER_RUNNER')
    cls=Q4Sampling if q4 else V41Sampling
    site=CDF_SITE if q4 else EXP_SITE
    g=get_tp_group()
    members=identity['tp']
    local=identity.get('replica',{}).get('physical',identity)
    require(list(g.ranks)==local['tp'] and g.world_size==len(members) and
            local['tp'][g.rank_in_group]==local['rank'] and
            members[g.rank_in_group]==identity['rank'],'SAMPLER_TP')
    _, leaf, fn, _ = inspect_reader(runner,cls.model,measure=identity['measure'])
    branch = ('categorical' if leaf.gumbel_sample is fn else 'kernel_override') if q4 else 'exponential_noise'
    spec=model_contract(CONTRACTS[SAMPLING_NAME],cls.model)
    proof=cls.operands(runner.sampler)
    owner=dict(members=members,member=g.rank_in_group,layout='unsharded_sampler')
    evidence={}
    for module,reference in SOURCES[cls.model].items():
        if q4 and branch == 'categorical':
            if module.endswith(('triton_kernel_overrides', 'triton_utils.dispatcher')):
                continue
            if module == _CDF:
                module = categorical_module(leaf).__name__
        observe_source(sys.modules.get(module),module,(reference,),evidence)
    facts=dict(model=cls.model,consumer=SAMPLING.reader(cls.model),
               mode=spec.mode,gain=spec.gain,version=spec.version)
    witness=location_identity(identity,site,cls.__name__,owner,
                              dict(operands=proof,role=SAMPLING.version,dispatch=facts))
    result=dict(site=site,upstream=evidence,method=cls.__name__,role=SAMPLING.key,dispatch=facts,
                ownership=owner,witness=witness,operands=proof,replica=proof)
    if q4 and 'replica' not in identity:
        # The paired inventory already collects both fingerprints once.
        from .service_qsa_replicas import RUNNERS
        for module,_,reference in RUNNERS:
            observe_source(sys.modules.get(module),module,(reference,),evidence)
    result['branch'] = branch
    return result,runner.sampler,cls


def validate_group(sites,members,spec):
    require(len(sites)==len(members)>0 and len(set(members))==len(members)
            and spec.role==SAMPLING,'SAMPLER_GROUP')
    model=sites[0]['dispatch']['model']
    require(model in SOURCES,'SAMPLER_MODEL')
    resolved=model_contract(spec,model)
    counter = resolved.mode == 'repeat_counter'
    for i,x in enumerate(sites):
        require(x['method']==('Q4Sampling' if counter else 'V41Sampling')
                and x['site']==(CDF_SITE if counter else EXP_SITE)
                and x.get('branch') == sites[0].get('branch')
                and x['role']==SAMPLING.key and x['operands']==x['replica']==sites[0]['operands']
                and x['ownership']==dict(members=list(members),member=i,layout='unsharded_sampler')
                and x['dispatch']==dict(model=model,mode=resolved.mode,gain=resolved.gain,
                                        version=resolved.version,consumer=SAMPLING.reader(model)),
                'SAMPLER_GROUP_IDENTITY')
