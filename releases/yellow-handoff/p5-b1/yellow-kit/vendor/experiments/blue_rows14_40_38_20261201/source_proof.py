"""Compare shipped execution files with each accepted attempt's immutable source."""
import argparse,hashlib,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def current(name):return HERE/name[5:] if name.startswith('demo/') else REPO/name
def main():
    p=argparse.ArgumentParser();p.add_argument('--row40',required=True);p.add_argument('--native',required=True);a=p.parse_args()
    shared=json.loads((HERE/'shared-byte-comparison.json').read_bytes())
    for item in shared['files']:
        assert sha((REPO/item['path']).read_bytes())==item['current_sha256'],'SHARED_FILE_DRIFT:'+item['path']
    common=[r['path'] for r in shared['files'] if Path(r['path']).suffix in ('.py','.json')]+['src/demoncat/runtime/vllm_ascend/worker_extension/external_request_range.py']
    common+=['experiments/worker_core_v11_20261118/'+f.name for f in (REPO/'experiments/worker_core_v11_20261118').glob('*.py')]
    row38=['fault_injection/engines/collective_quant_error.py','fault_injection/sites/collective38.py','demo/row38_product.py']
    row14=['fault_injection/engines/kv_quant_loss.py','demo/kv_rows_provider.py','demo/kv_pre_rope.py','demo/kv_byte_audit.py']
    cases={'h7':row38,'h13':row14,a.row40:row14+['demo/kv_misdirect_provider.py','demo/kv_effect_evidence.py','demo/kv_rows_product.py'],a.native:row38+['fault_injection/sites/collective38_native.py','demo/row38_native_product.py','demo/hccl_quant.cpp','demo/build_native.py']}
    output=dict(base_commit=shared['base_commit'],shared_approved_changes=shared['approved_changes'],attempts={})
    for attempt,specific in cases.items():
        raw=(HERE/'evidence'/attempt/'source_manifest.json').read_bytes();manifest=json.loads(raw);records=[]
        for name in sorted(set(common+specific)):
            assert name in manifest,'TESTED_FILE_MISSING:'+attempt+':'+name
            digest=sha(current(name).read_bytes());assert digest==manifest[name]['sha256'],'EXECUTION_FILE_CHANGED:'+attempt+':'+name
            records.append(dict(path=name,sha256=digest,byte_equal=True))
        output['attempts'][attempt]=dict(source_manifest_sha256=sha(raw),files=records)
    original=json.loads((HERE/'evidence/h13/source_manifest.json').read_bytes())['demo/kv_rows_product.py']['sha256']
    output['h13_harness_only_delta']=dict(original_sha256=original,current_sha256=sha((HERE/'kv_rows_product.py').read_bytes()),reason='Later row40-only nonfinite observation/completion path and error-body reporting; row14 injection files above are byte-identical. Original h13 harness is included in validation.')
    (HERE/'tested-source-comparison.json').write_bytes((json.dumps(output,indent=2)+'\n').encode())
    print(json.dumps({k:len(v['files']) for k,v in output['attempts'].items()}))
if __name__=='__main__':main()
