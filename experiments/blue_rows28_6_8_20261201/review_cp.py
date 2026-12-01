"""Execute exact installed-source configuration guards without importing NPU code.

This is a configuration census, not a model/NPU acceptance test.
"""
import ast,hashlib,json
from pathlib import Path
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
sources=json.loads((HERE/'source_cache/runtime_sources.json').read_bytes())
sources.update(json.loads((HERE/'source_cache/cp-sources.json').read_text(encoding='utf-8-sig')))
config_raw=(HERE/'source_cache/26_config.json').read_bytes()
config=json.loads(config_raw)['text_config']
records=[]
def check(path,name,args):
    item=sources[path];source=item['source']
    assert hashlib.sha256(source.encode()).hexdigest()==item['sha256']
    matches=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(matches)==1
    node=matches[0];excerpt='\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])
    node.decorator_list=[]
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    ast.fix_missing_locations(tree);namespace={};exec(compile(tree,path,'exec'),namespace)
    try:namespace[name](*args)
    except (AssertionError,ValueError,NotImplementedError) as e:result=dict(type=type(e).__name__,message=str(e))
    else:raise AssertionError('EXPECTED_CP_REFUSAL_MISSING')
    records.append(dict(path=path,source_sha256=item['sha256'],line=node.lineno,excerpt=excerpt,result=result))
parallel=NS(tensor_parallel_size=2,pipeline_parallel_size=1,prefill_context_parallel_size=2,decode_context_parallel_size=2,enable_expert_parallel=False)
model=NS(model_arch_config=NS(total_num_attention_heads=config['num_attention_heads']),use_mla=False,
    get_total_num_kv_heads=lambda:config['num_key_value_heads'],multimodal_config=None)
check('/vllm-workspace/vllm-ascend/vllm_ascend/platform.py','_validate_parallel_config',(None,NS(use_v2_model_runner=False,parallel_config=parallel)))
check('/vllm-workspace/vllm/vllm/config/model.py','verify_with_parallel_config',(model,parallel))
check('/vllm-workspace/vllm/vllm/v1/worker/gpu/pcp_manager.py','validate_config',(NS(parallel_config=parallel,model_config=model),False))
report=dict(status='BLOCKED_CURRENT_COMBINATION_NO_CP_INJECTION',method='EXECUTED_EXACT_SOURCE_GUARDS_WITH_REAL_CONFIG_DIMENSIONS_NO_MODEL_LOAD',
    image_id='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',
    config_sha256=hashlib.sha256(config_raw).hexdigest(),tp=2,num_attention_heads=config['num_attention_heads'],num_key_value_heads=config['num_key_value_heads'],
    records=records,qualification_granted=False,decision_required='SUPPORTED_CP_DEPLOYMENT_OR_SEPARATELY_NAMED_EFFECT_PROXY_OR_DEFER')
(HERE/'row8-cp-review.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(report['status'])
for record in records:print(record['result'])
