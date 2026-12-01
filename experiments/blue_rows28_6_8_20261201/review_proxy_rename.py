"""Keep old h5 evidence immutable; prove name-only transition separately."""
import ast,hashlib,json,tarfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def semantics(raw):
    tree=ast.parse(raw)
    return ast.dump(ast.Module(body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))],type_ignores=[]),include_attributes=False)
with tarfile.open(HERE/'evidence/h5/source.tar.gz','r:gz') as t:
    old=t.extractfile('fault_injection/sites/fia28_query_partition.py').read()
    harness=t.extractfile('demo/row28_product.py').read()
new=(REPO/'fault_injection/sites/fia28_query_partition.py').read_bytes()
assert semantics(old)==semantics(new),'INJECTION_BEHAVIOR_CHANGED'
expected=harness.replace(b"'external.row28_legal_query32'",b"'external.row28_legal_query32_proxy'").replace(b"'row28_legal_query32'",b"'row28_legal_query32_proxy'").replace(b'CANDIDATE_TWO_OWNERS_COMPLETE_B8_TILING_CORRESPONDENCE_PENDING',b'EFFECT_PROXY_TWO_OWNERS_COMPLETE_NOT_B8_ROOT_REPRODUCTION')
assert expected==(HERE/'row28_product.py').read_bytes(),'NON_NAMING_HARNESS_CHANGE'
review=json.loads((HERE/'h5-review.json').read_bytes())
assert review['status']=='EFFECT_AND_RECOVERY_PASSED_ORIGINAL_ROOT_UNPROVEN'
result=dict(status='EFFECT_PROXY_PASSED_A2',decision='Owner approval 2026-12-01 attachment daa7a742-d7dd-4f95-8ef3-81015685edb5',
    mechanism='28.fia.query_partition_proxy',external_mechanism='external.row28_legal_query32_proxy',
    historical_external_name='external.row28_legal_query32',old_alias_retained=False,
    historical_receipt_sha256=review['receipt_sha256'],h5_source_manifest_sha256=review['source_manifest_sha256'],
    old_site_sha256=sha(old),new_site_sha256=sha(new),function_and_class_ast_unchanged=True,harness_only_name_and_status_changed=True,
    new_npu_run=False,a3_qualification_granted=False,limitation='Effect proxy only; no native B8 internal tiling reproduction or historical root attribution',
    coverage=review['coverage'])
(HERE/'proxy-rename-review.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
print(result['status'])
