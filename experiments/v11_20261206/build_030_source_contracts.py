"""Add only adapted 0.30 branches, from pinned public source originals."""
import argparse,hashlib,json,pathlib,pprint,sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from fault_injection.b3.source_contracts import describe_source

SPECS={
 'quant.dynamic':('vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py',
   ['AscendW8A8DynamicLinearMethod.prepare_input_for_overlap','AscendW8A8DynamicLinearMethod.apply']),
 'quant.prepared':('vllm_ascend/quantization/prepared_linear_input.py',['PreparedLinearInput']),
 'native.norm':('vllm_ascend/ops/layernorm.py',['AscendRMSNorm.forward_oot']),
 'native.decoder':('vllm_ascend/patch/worker/patch_qwen3_5.py',['AscendQwen3_5DecoderLayer.forward']),
 'rope.attention':('vllm_ascend/patch/worker/patch_qwen3_5.py',['AscendQwen3NextAttention.forward']),
 'attention.backend':('vllm_ascend/attention/attention_v1.py',
   ['AscendAttentionBackendImpl.forward','AscendAttentionBackendImpl.forward_impl','AscendAttentionBackendImpl.reshape_and_cache','AscendAttentionBackendImpl._reshape_and_cache_pcp']),
}

def build(root,output):
    manifest={r['path']:r['sha256'] for r in json.loads((root/'vllm-ascend.json').read_bytes())['files']}
    contracts={}
    for key,(name,entries) in SPECS.items():
        raw=(root/'vllm-ascend'/name).read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=manifest[name]:raise ValueError('PUBLIC_SOURCE_MANIFEST_MISMATCH:'+name)
        contracts[key]=[dict(id='030.'+key,origin_sha256=digest,description=describe_source(raw,entries))]
    output.write_text('"""Reviewed 0.30 adapted branches; generated from fixed public originals."""\nCONTRACTS = '+pprint.pformat(contracts,width=120,sort_dicts=True)+'\n',encoding='utf8')
    print(json.dumps(dict(keys=list(contracts),sha256=hashlib.sha256(output.read_bytes()).hexdigest())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('public',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args();build(a.public,a.output)
