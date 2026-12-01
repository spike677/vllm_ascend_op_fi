"""Review SHA-identified, read-only copies from the actual runtime image."""
import ast,hashlib,json,pathlib,sys

root=pathlib.Path(sys.argv[1]); index=json.loads((root/'index.json').read_text())
out=pathlib.Path(__file__).parent
def read(name):
    item=index[name];raw=(root/item['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==item['sha256']
    return raw.decode()
def function(source,name):
    nodes=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1,(name,len(nodes))
    return ast.get_source_segment(source,nodes[0])

backend='vllm_ascend/attention/attention_v1.py'
selector='vllm/v1/worker/utils.py'
method=function(read(backend),'get_supported_kernel_block_sizes')
selection=function(read(selector),'select_common_block_size')
ns={'AttentionBackend':object,'MultipleOf':type('MultipleOf',(),{})}
exec(compile('from __future__ import annotations\n'+method+'\n'+selection,'sha_verified_runtime_extract','exec'),ns)
Backend=type('Backend',(),{'get_supported_kernel_block_sizes':staticmethod(ns['get_supported_kernel_block_sizes'])})
trials=[]
for size in (64,128,256,512,1536,3072):
    try:trials.append({'manager_block_size':size,'kernel_block_size':ns['select_common_block_size'](size,[Backend])})
    except ValueError as e:trials.append({'manager_block_size':size,'error':str(e)})
files={name:index[name]['sha256'] for name in (backend,selector,'vllm_ascend/utils.py','vllm_ascend/worker/model_runner_v1.py','vllm/v1/engine/core_client.py','vllm_ascend/batch_invariant.py')}
snippets={'get_supported_kernel_block_sizes':method,'select_common_block_size':selection,
          'refresh_block_size':function(read('vllm_ascend/utils.py'),'refresh_block_size'),
          'make_client':function(read('vllm/v1/engine/core_client.py'),'make_client')}
for name,begin,end in [('vllm_ascend/worker/model_runner_v1.py',4477,4493),('vllm_ascend/worker/model_runner_v1.py',4631,4652),('vllm_ascend/batch_invariant.py',64,92)]:
    snippets[name+':'+str(begin)]= '\n'.join(read(name).splitlines()[begin-1:end])
result={'image':'sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',
        'evidence':'actual-image source SHA and CPU execution of extracted selector, not NPU validation',
        'files':files,'snippets':snippets,'trials':trials}
(out/'evidence/g0-source-audit.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
census={'status':'NO_TWO_DISTINCT_KERNEL_CONFIGS_IN_REVIEWED_BACKEND',
        'supported_kernel_block_sizes':ns['get_supported_kernel_block_sizes'](),
        'trials':trials,'npu_configs_ab_tested':False,'fia_low_level_other_sizes_supported':None,
        'reason':'Hybrid cache splitting uses the single registered kernel block size 128. Larger manager blocks do not provide a second FIA block size. Low-level FIA support beyond this backend is not established.',
        'source_evidence':'evidence/g0-source-audit.json'}
(out/'fault33_blocksize_census_20261201.json').write_bytes((json.dumps(census,indent=2)+'\n').encode())
print(json.dumps(census,indent=2))
