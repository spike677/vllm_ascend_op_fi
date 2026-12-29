"""Read-only runtime attestation and opt-in, instance-scoped development trials.

An operator may supply a private, read-only file on the isolated deployment.
No client command carries permission. Nothing here registers a qualification.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import time

from .environment import fingerprint
from .service_profiles import Q4, V41


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


# Registered identities, including conversions performed by the model loader.
# The model reference and the semantic operator adapters remain independent.
IDENTITIES = {
    'q4': (('qwen4_moe','qwen4_moe_text','Qwen4MoeForConditionalGeneration',None),
           ('qwen4_exp','qwen4_exp_text','Qwen4MoeForConditionalGeneration',None)),
    'v41': (('deepseek_v41','deepseek_v41_text','DeepseekV41ForCausalLM',None),
            ('deepseek_v41','deepseek_v41','DeepseekV41ForCausalLM','DeepseekV41Config')),
}


def identity_rules(profile):
    return [dict(outer=a,text=b,architecture=c,config_class=d)
            for a,b,c,d in IDENTITIES[profile]]


def identity_matches(runner,rules):
    cfg = runner.vllm_config.model_config
    outer = getattr(cfg, 'hf_config', None)
    text = getattr(cfg, 'hf_text_config', None)
    family = (getattr(outer, 'model_type', None), getattr(text, 'model_type', None))
    architectures = getattr(outer, 'architectures', None)
    if not isinstance(architectures,(list,tuple)):
        return 0
    return sum(family==(r['outer'],r['text']) and r['architecture'] in architectures
               and (r['config_class'] is None or
                    type(outer).__name__==type(text).__name__==r['config_class']) for r in rules)


def identify(runner):
    from .bindings.adapters import probe
    from .bindings.config import settings
    if settings():
        from .service_model_manifest import service
        doc = service().release.native_document
        return probe(doc).projection if identity_matches(runner,doc['identity']) == 1 else None
    # Historical offline fixtures without a selected external document.
    from .bindings.adapters import LAYOUTS
    matches = [a.projection for a in LAYOUTS if a.key in IDENTITIES
               and identity_matches(runner, identity_rules(a.key)) == 1]
    return matches[0] if len(matches)==1 else None


def runner_api(runner):
    kind = type(runner).__module__
    if kind == 'vllm_ascend.worker.v2.model_runner' and callable(getattr(runner, 'prepare_inputs', None)):
        return 'v2'
    if kind == 'vllm_ascend.worker.v1.model_runner' and callable(getattr(runner, '_prepare_inputs', None)):
        return 'v1'
    return 'unknown'


def deployment(runner):
    config = runner.vllm_config
    pc = config.parallel_config
    profile = identify(runner)
    cfg = getattr(config.model_config, 'hf_text_config', None)
    fields = ('model_type','num_hidden_layers','hidden_size','num_attention_heads',
              'num_key_value_heads','head_dim','index_source_layer_ids','kv_source_layer_ids',
              'compress_ratios','index_n_heads','index_head_dim','q_lora_rank')
    outer = getattr(config.model_config, 'hf_config', None)
    return dict(model_role=profile.role if profile else None, runner=runner_api(runner),
                outer_type=getattr(outer, 'model_type', None), text_type=getattr(cfg, 'model_type', None),
                architectures=list(getattr(outer, 'architectures', None) or []),
                config_sha256=fingerprint({k:getattr(cfg, k, None) for k in fields}),
                tp_size=pc.tensor_parallel_size, ep_enabled=pc.enable_expert_parallel,
                pcp=getattr(pc, 'prefill_context_parallel_size', 1),
                dcp=getattr(pc, 'decode_context_parallel_size', 1),
                dp=pc.data_parallel_size, pp=pc.pipeline_parallel_size,
                dbo=getattr(pc, 'enable_dbo', False), lora=config.lora_config is not None,
                external_kv=config.kv_transfer_config is not None,
                speculative=config.speculative_config is not None,
                eager=config.model_config.enforce_eager,
                prefix=config.cache_config.enable_prefix_caching,
                asynchronous=config.scheduler_config.async_scheduling,
                max_model_len=getattr(config.model_config,'max_model_len',None),
                max_batched_tokens=getattr(config.scheduler_config,'max_num_batched_tokens',None),
                capacity=config.scheduler_config.max_num_seqs)


def ownership(runner, target, role, rank, tp):
    """The replica is not split. Q plus gate is column-parallel, KV may replicate."""
    cfg = runner.vllm_config.model_config.hf_text_config
    shard = tp.index(rank)
    size = len(tp)
    if role is V41:
        require(tuple(target.weight.shape) == (cfg.q_lora_rank, cfg.index_n_heads*cfg.index_head_dim),
                'SERVICE_REPLICA_GEOMETRY')
        return dict(layout='replicated', heads=[0, cfg.index_n_heads])
    require(role is Q4, 'SERVICE_MODEL_UNKNOWN')
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    dim = cfg.head_dim
    require(heads % size == 0 and (kv % size == 0 or size % kv == 0) and
            target.total_num_heads == heads * 2 and target.total_num_kv_heads == kv and
            target.head_size == dim, 'SERVICE_GATE_OR_KV_LAYOUT')
    local = heads // size
    width = max(1, kv // size)
    start = shard * kv // size
    return dict(layout='q_gate_k_v', q=[shard*local,(shard+1)*local],
                kv=[start, start+width], columns=[2*local*dim, width*dim, width*dim])


def location_identity(identity, site, method, owner, operands):
    # Boot changes on restart. Never transfer an approval to a replacement group.
    common = {k:identity[k] for k in ('boot','rank','hardware','tp','ep','profile',
                                      'runtime','versions','measure','plugin')}
    if 'model_release' in identity:
        common['model_release']=identity['model_release']
    return fingerprint(dict(**common, implementation=identity['software']['sha256'],
                            site=site, adapter=method, ownership=owner, operands=operands))


def _unique(items):
    obj = dict(items)
    require(len(items)==len(obj), 'SERVICE_TRIAL_DUPLICATE_FIELD')
    return obj


def permit(name, witness, rank, tp, boots):
    """Re-read only at discovery and before enable. Rollback never uses this file."""
    from .bindings.config import settings
    cfg = settings()
    raw = cfg.directory() / 'permit.json' if cfg else os.environ.get('DCAT_SERVICE_TRIAL_FILE')
    require(raw, 'SERVICE_READ_ONLY')
    path = Path(raw)
    if cfg:
        from .service_catalogue import ALIAS_NAME
        if name == ALIAS_NAME and (path.parent / 'alias.json').is_file():
            from hashlib import sha256
            require((path.parent / 'cold').read_text(encoding='ascii') ==
                    sha256(path.read_bytes()).hexdigest(), 'SERVICE_TRIAL_DRIFT')
            path = path.parent / 'alias.json'
    require(path.exists(), 'SERVICE_READ_ONLY')
    require(path.is_absolute() and path.resolve() == path and path.is_file(),
            'SERVICE_TRIAL_PATH')
    with path.open('rb') as f:
        node = os.fstat(f.fileno())
        require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and node.st_size<=65536 and
                (os.name=='nt' or (node.st_uid in (0,os.geteuid()) and not node.st_mode & 0o377)),
                'SERVICE_TRIAL_OWNERSHIP')
        data = f.read(65537)
    doc = json.loads(data, object_pairs_hook=_unique)
    require(isinstance(doc,dict) and set(doc)=={'scope','expires','boots','targets'} and
            isinstance(doc['targets'], dict) and
            doc['scope']=='isolated-development' and
            (doc['expires'] is None if cfg else type(doc['expires']) is int and
             time.time() < doc['expires'] <= time.time()+7200), 'SERVICE_TRIAL_SCOPE')
    keys = {str(r) for r in tp}
    require(keys and set(boots)==keys and doc['boots']==boots and
            all(type(b) is str and b for b in boots.values()), 'SERVICE_TRIAL_GROUP')
    allow = doc['targets'].get(name)
    require(isinstance(allow,dict) and set(allow)==keys and allow[str(rank)]==witness,
            'SERVICE_TRIAL_TARGET')
    return hashlib.sha256(data).hexdigest()


def observe_role(name, model, *, deployment_ok, edge, frame, cache):
    """Classify one observation. No transition, write capability or qualification."""
    from .service_catalogue import CONTRACTS, variant, model_contract
    from .readonly_v2_rows import RequestAttempt

    def result(decision, reason):
        return dict(decision=decision, reason=reason, write_authorized=False)

    if deployment_ok is not True or type(model) is not str or not model:
        return result('BLOCKED', 'DEPLOYMENT')
    if type(name) is not str or name not in CONTRACTS:
        return result('NOT_APPLICABLE', 'NO_SERVICE_RECIPE')
    if type(edge) is not dict or type(frame) is not dict:
        return result('BLOCKED', 'MISSING_OBSERVATION')
    try:
        expected = variant(name, model)
        role = model_contract(CONTRACTS[name], model).role
        reader = role.reader(model)
    except (KeyError, ValueError):
        return result('BLOCKED', 'UNKNOWN_BINDING')
    if (edge.get('variant') != expected or edge.get('model') != model
            or edge.get('consumer') != role.consumer):
        return result('BLOCKED', 'VARIANT_DRIFT')
    if edge.get('present') is False:
        return result('NOT_APPLICABLE', 'NO_MATCHING_OPERAND')
    if edge.get('present') is not True or edge.get('reader') != reader:
        return result('BLOCKED', 'READER_UNPROVEN')
    if cache not in ('KV_CONDITION_ONLY', 'LOCAL_CONDITION_ONLY'):
        return result('BLOCKED', 'CACHE_UNPROVEN')
    attempt = frame.get('attempt')
    if (type(attempt) is not RequestAttempt or attempt != edge.get('attempt')
            or attempt.role != frame.get('role') or attempt.producer != frame.get('producer')):
        return result('BLOCKED', 'ATTEMPT_DRIFT')
    if frame.get('role') == 'assistant':
        return result('SKIP', 'ASSISTANT_READ_ONLY')
    if frame.get('position_proven') is not True:
        return result('BLOCKED', 'POSITION_UNPROVEN')
    if frame.get('phase') not in ('prefill', 'ordinary', 'verify'):
        return result('SKIP', 'NO_TARGET_FORWARD') if frame.get('phase') in (
            'rejected_tail', 'recovery', 'bonus') else result('BLOCKED', 'UNKNOWN_PHASE')
    if not edge.get('producer') or edge['producer'] != frame.get('producer'):
        return result('BLOCKED', 'PRODUCER_DRIFT')
    if expected['mode'] in ('patch_truncate_fp16', 'patch_asymmetric'):
        if edge.get('operator') == 'linear':
            return result('NOT_APPLICABLE', 'REQUIRES_CONV3D')
        if edge.get('operator') != 'conv3d':
            return result('BLOCKED', 'PATCH_OPERATION')
    if expected['mode'] == 'previous_scale':
        if edge.get('separate') is not True or edge.get('control_reader_unchanged') is not True:
            return result('BLOCKED', 'SHARED_READER_UNPROVEN')
        if frame.get('predecessor') is False:
            return result('SKIP', 'NO_CONTIGUOUS_DONOR')
        if frame.get('predecessor') is not True:
            return result('BLOCKED', 'UNPROVEN_DONOR')
    if frame.get('trigger') is False:
        return result('SKIP', 'NO_TRIGGER')
    if frame.get('trigger') is not True or edge.get('operand_read') is not True:
        return result('BLOCKED', 'MISSING_READ')
    return result('MATCH', 'OBSERVED_READER_ONLY')
