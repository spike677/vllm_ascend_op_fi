"""Build a reviewable conservative policy, not an admission record.

Literal catalog records are projected separately; executable code around them
remains shared. Installed-runtime wiring is pending. This draft cannot freeze.
"""
import ast
import hashlib
import json
from pathlib import Path
from dcatpfi_tools.mechanism_identity import build_from_reader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIVATE={
    'fault_injection/engines/mantissa3.py': {'3.act_fn_output_mantissa3_round'},
    'fault_injection/engines/kv_quant_loss.py': {
        'external.row14_'+fmt+'_'+gran+'_'+scale
        for fmt in ('int8','fp8') for gran in ('token','head') for scale in ('post','pre_saturating')
    } | {'external.row40_in_block','external.row40_cross_block'},
    'fault_injection/engines/collective_quant_error.py': {'external.row38_entry_int8','external.row38_hccl_int8'},
}
W='src/demoncat/runtime/vllm_ascend/worker_extension/'
CATALOGS={
    'fault_injection/catalog.py':dict(kind='python_call_sequence',name='CAPABILITIES',record_type='Capability',record_constructors=['Evidence']),
    'fault_injection/delivery_scope.py':dict(kind='python_literal_dict',name='_SCOPES'),
    'fault_injection/product_contract.py':dict(kind='python_string_sequence',name='PRODUCT_CANDIDATES'),
    W+'approved_external_names.py':dict(kind='python_literal_dict',name='ALIASES',match='value'),
    W+'persistent_cli_capabilities.py':dict(kind='python_string_sequence',name='NAMES'),
    W+'continuous_binding.py':dict(kind='python_string_sequence',name='SUPPORTED'),
}


def arithmetic_only(path):
    raw=path.read_bytes();tree=ast.parse(raw)
    for node in tree.body:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        if isinstance(node,ast.Import) and all(a.name=='torch' for a in node.names):continue
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and not node.decorator_list:continue
        raise ValueError('PRIVATE_MODULE_INITIALIZATION_REVIEW_REQUIRED:'+str(path))
    forbidden={'setattr','delattr','exec','eval','compile','__import__','register_forward_hook',
               'register_forward_pre_hook','register','monkeypatch','__enter__','__exit__'}
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
            if name in forbidden:raise ValueError('PRIVATE_MODULE_SHARED_SIDE_EFFECT_REVIEW_REQUIRED:'+str(path))
    return hashlib.sha256(raw).hexdigest()


def generate():
    scope=json.loads((HERE/'execution-scope-migrated-20261202.json').read_bytes())
    names={row['mechanism'] for row in scope['rows']}
    if len(names)!=49:raise ValueError('EXACT_49_MECHANISMS_REQUIRED')
    all_files={p for row in scope['rows'] for p in row['dependencies']}
    if not set(PRIVATE)<=all_files:raise ValueError('PRIVATE_FILE_OUTSIDE_REVIEWED_SCOPE')
    shared=all_files-set(PRIVATE)-set(CATALOGS)-{W+'qwen38/catalog.py'}
    shared.add('dcatpfi_tools/mechanism_identity.py')
    shared.add(W+'product_mechanism_identity.py')
    # Runtime preload libraries are conservative shared dependencies in this
    # first policy; narrow only with actual per-profile loaded-library proof.
    native=HERE/'evidence/native-freeze-1796197060600190400'
    native_paths={}
    for name in ('libdcat_postwrite.so','libblue_hccl_quant.so','libhccl_observe.so'):
        p=native/name
        if not p.is_file():raise ValueError('REVIEWED_NATIVE_FILE_MISSING:'+name)
        logical='native/'+name
        native_paths[logical]=p
        shared.add(logical)
    private_review={p:dict(sha256=arithmetic_only(ROOT/p),mechanisms=sorted(ms),
        reason='Reviewed arithmetic-only module; no hook, registry, lifetime or recovery installation. Re-review required if that changes.')
        for p,ms in PRIVATE.items()}
    policy=dict(schema='dcat.closure.policy.v1',status='DRAFT_RUNTIME_WIRING_PENDING',
        qualification_granted=False,shared_files=sorted(shared),mechanisms={})
    for mechanism in sorted(names):
        policy['mechanisms'][mechanism]=dict(private_files=sorted(p for p,ms in PRIVATE.items() if mechanism in ms),
            catalogs=[dict(path='dcatpfi_tools/metadata.json',record_key=mechanism,
                selector=dict(kind='json_records',path=['mechanisms'],key_field='mechanism'))]+
                [dict(path=p,record_key=mechanism,selector=dict(s,allow_absent=True)) for p,s in CATALOGS.items()]+
                [dict(path=W+'qwen38/catalog.py',record_key=mechanism.removeprefix('external.') if name=='values' else mechanism,
                    selector=dict(kind='python_literal_dict',name=name,scope=[scope_name],allow_absent=True,
                                  other_literal_dicts=[dict(name=other_name,scope=[other_scope])]))
                 for name,scope_name,other_name,other_scope in [('values','persistent_factories','external','resolve'),
                                                               ('external','resolve','values','persistent_factories')]])
    sizes=[]
    for mechanism in sorted(names):
        closure=build_from_reader(mechanism,policy,
            lambda name:(native_paths[name] if name in native_paths else ROOT/name).read_bytes())
        sizes.append(dict(mechanism=mechanism,mechanism_closure_sha256=closure['mechanism_closure_sha256'],
            file_count=len(closure['manifest']['files']),catalog_records=len(closure['manifest']['catalogs'])))
    review=dict(schema='dcat.closure.policy.review.v1',status=policy['status'],qualification_granted=False,
        shared_count=len(shared),shared_files=sorted(shared),private_review=private_review,rows=sizes,
        remaining=['Computed variant-generation code remains shared; only explicitly literal record containers are projected',
                   'Bind installed capabilities, session, admission, records and L3 to closure plus deployment facts',
                   'No old evidence may be reused by this draft'])
    for name,value in [('mechanism-closure-policy-draft-20261202.json',policy),('mechanism-closure-review-20261202.json',review)]:
        (HERE/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(shared_count=len(shared),mechanisms=len(sizes),file_counts=sorted({r['file_count'] for r in sizes}),status=policy['status'])))


if __name__=='__main__':generate()
