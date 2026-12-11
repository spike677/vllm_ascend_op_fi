"""Explicit image/model separation for source-reviewed development windows."""
from pathlib import Path
import hashlib,json

MODELS={
    'qwen38':('/home/models/Eco-Tech/Qwen3.8-27B-w8a8','Qwen3_5ForConditionalGeneration'),
    'v2lite':('/home/haoran/models/DeepSeek-V2-Lite-W8A8','DeepseekV2ForCausalLM'),
    'qwen4':('/home/dcat-q38-full-20261201/qwen4-s0-20261208/model','Qwen4MoeForConditionalGeneration'),
}

def select(model,image_profile,names):
    if model not in MODELS:raise ValueError('UNKNOWN_WINDOW_MODEL')
    if model=='qwen4':
        if image_profile!='qwen4':raise ValueError('QWEN4_IMAGE_REQUIRED')
        if not names or any(n.startswith('vision.') or n=='rope.position_clip' for n in names):
            raise ValueError('QWEN4_M3_EXPLICIT_TEXT_SCOPE_REQUIRED')
    if model=='v2lite':
        plan=json.loads(Path(__file__).with_name('p3-v2lite-plan.json').read_bytes())['profiles'][image_profile]
        if not names or not set(names)<=set(plan['trial_names']):
            raise ValueError('V2LITE_FROZEN_PREDICTION_TRIAL_NAMES_REQUIRED')
    return MODELS[model][0]

def configure_args(args,model):
    if model=='qwen38':return list(args)
    result=list(args);i=result.index('--limit-mm-per-prompt')
    if model=='v2lite':
        del result[i:i+2]
        return result
    result[i+1]='{"image":0,"video":0}'
    result.append('--language-model-only')
    return result


def cold_start(model, request, rpc, root, body):
    """One non-injected Qwen4 compile warmup, outside qualification evidence."""
    if model!='qwen4':return
    from p3_live_checks import actual_members,audit_members
    members=actual_members(rpc('group',{}))
    before=rpc('audit',{});audit_members(before,members)
    plan=dict(model=model,runs=1,timeout_seconds=600,injection=False,
        counted_as_validation=False,reason='w47 first indexer compilation exceeded validation request timeout',
        request=body,audit_before=before)
    target=Path(root)/'cold-start-warmup.json'
    target.write_text(json.dumps(plan,indent=2)+'\n')
    result=request('/v1/completions',body,timeout=600)
    plan['response']=result
    target.write_text(json.dumps(plan,indent=2)+'\n')
    if 'error' in result or not result.get('choices'):raise ValueError('QWEN4_COLD_START_GENERATION_FAILED')
    after=rpc('audit',{});plan['audit_after']=after
    target.write_text(json.dumps(plan,indent=2)+'\n');audit_members(after,members)

def record(model,root):
    folder=Path(MODELS[model][0]);config=folder/'config.json';raw=config.read_bytes()
    value=json.loads(raw);architectures=value.get('architectures',[])
    # Qwen3.8's deployment name is historical; its exact architecture is
    # recorded from the immutable config rather than inferred from the name.
    if model in ('qwen4','v2lite') and architectures!=[MODELS[model][1]]:
        raise ValueError('WINDOW_MODEL_ARCHITECTURE_CHANGED')
    if model=='v2lite':
        plan=json.loads(Path(__file__).with_name('p3-v2lite-plan.json').read_bytes())
        expected={v['config_sha256'] for v in plan['profiles'].values()}
        if hashlib.sha256(raw).hexdigest() not in expected:raise ValueError('V2LITE_FROZEN_CONFIG_CHANGED')
    result=dict(model=model,readonly_path=str(folder),architectures=architectures,
        config_sha256=hashlib.sha256(raw).hexdigest(),model_mount='read_only')
    (Path(root)/'model-selection.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
