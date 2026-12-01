"""No-model checks; a successful result is NOT an A3 execution qualification."""
import argparse,hashlib,json,py_compile,ast
from pathlib import Path
from row31_config import configuration

def check(root, integrated=False):
    manifest=json.loads((root/'manifest.json').read_bytes())
    for name,row in manifest.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()):raise ValueError('UNSAFE_MANIFEST_PATH')
        raw=path.read_bytes()
        assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],name
        if path.suffix=='.py':ast.parse(raw,filename=name)
    configs=json.loads((root/'tools/configs.json').read_bytes())
    assert len(configs['configs'])==4 and configs['row34']=='PAUSED_NOT_DELIVERED'
    for name in configs['configs']:configuration(name)
    try:configuration('34.shape_splitk_cast')
    except ValueError:pass
    else:raise AssertionError('ROW34_MUST_BE_CLOSED')
    if integrated:
        from fault_injection.quant_rows_contract import QuantRowsOptions
        from fault_injection.product_contract import PRODUCT_CANDIDATES
        from fault_injection.sites.quant_call import QuantCallSite
        from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
        for row in configs['configs'].values():
            assert row['mechanism'] in PRODUCT_CANDIDATES,'ROW31_ROUTE_NOT_PORTED'
            QuantRowsOptions(row['mechanism'],**row['options'])
            number,variant=row['mechanism'].split('.',1);FaultConfig(int(number),variant)
    return dict(status='PASSED',files=len(manifest),integrated_import=integrated,model_loaded=False,qualification_granted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--integrated',action='store_true');a=p.parse_args()
    print(json.dumps(check(a.root,a.integrated),sort_keys=True))
