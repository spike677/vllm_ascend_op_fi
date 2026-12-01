"""Device-free integrity/import check. Does not register an executable site."""
import argparse,hashlib,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    manifest=json.loads((a.source/'source_manifest.json').read_bytes())
    for name,item in manifest.items():
        f=a.source/name;assert f.resolve().is_relative_to(a.source.resolve())
        raw=f.read_bytes();assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256'],name
    from fault_injection.sites.rope6_clip import Rope6ClipSite
    from fault_injection.sites.fia28_query_partition import FIA28QueryPartitionSite
    from demoncat.runtime.vllm_ascend.worker_extension.external_context_range import context_limit,ROW6
    from fault_injection.product_contract import PRODUCT_CANDIDATES
    for name in (*PRODUCT_CANDIDATES,'external.row38_entry_int8','external.unknown'):
        assert context_limit(name)==(4096 if name=='33.paged_decode' else 1024)
    try:context_limit(ROW6)
    except RuntimeError:pass
    else:raise AssertionError('ROW6_UNREVIEWED_RANGE_OPEN')
    print(json.dumps(dict(status='PASSED_NO_DEVICE',files=len(manifest),site_registration=False,
        qualification_granted=False,source_manifest_sha256=hashlib.sha256((a.source/'source_manifest.json').read_bytes()).hexdigest())))
if __name__=='__main__':main()
