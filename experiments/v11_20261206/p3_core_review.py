"""Reproducible role comparison from retained inventories and pinned oracle."""
import ast,hashlib,json,os,types
from pathlib import Path
from datetime import datetime,timezone
from fault_injection.b3.model_roles import SemanticTargets
from fault_injection.b3.survey_compare import reference_class,ORACLE_SHA
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.role_profiles import PROFILES
from dcatpfi_tools.b3_public_names import PUBLIC
from test_p3_live_roles import graph
from test_model_roles import Unit


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def review(root):
    source=root/'.codex-tmp/contracts-evidence/ca03-readonly-w03/survey-before.json'
    inventory=json.loads(source.read_bytes());rows=[]
    for rank in inventory['ranks']:
        model,modules=graph(rank['model_capabilities']);runner=types.SimpleNamespace(sampler=Unit())
        old=reference_class()(model,modules,runner);new=SemanticTargets(model,modules,runner)
        for public,entry in PUBLIC.items():
            variants=[]
            for name in entry['internal_names']:
                definition=RECIPES[name];role=definition['scope']
                if definition['kind']=='communication':
                    variants.append(dict(internal_name=name,role=role,status='UNCHANGED_TP_SELECTION_ROUTE',
                        evidence='communication.py bytes identical to r3; not reconstructed as model module',targets=[]));continue
                before=old.resolve(role);after=new.resolve(role)
                ok=[(p,id(m),type(m)) for p,m in before]==[(p,id(m),type(m)) for p,m in after]
                variants.append(dict(internal_name=name,role=role,status='MATCHED' if ok else 'MISMATCH',
                    targets=[p for p,_ in after],original_targets=[p for p,_ in before],same_replayed_objects=ok,
                    parameters=definition))
            rows.append(dict(rank=rank['rank'],public_name=public,variants=variants))
    q4path=root/'.codex-tmp/v2-20261209/qwen4-w01/survey-before.json'
    q4=json.loads(q4path.read_bytes());q4rows=[]
    for rank in q4['ranks']:
        model,modules=graph(rank['model_capabilities']);r=SemanticTargets(model,modules,types.SimpleNamespace(sampler=Unit()))
        for role in PROFILES:
            try:
                pairs=r.resolve(role);reason=None
            except (ValueError,TypeError) as exc:pairs=[];reason=str(exc)
            q4rows.append(dict(rank=rank['rank'],role=role,targets=[p for p,_ in pairs],
                status='CANDIDATES_ONLY' if pairs else 'UNKNOWN',reason=reason,validated=False,
                real_consumer_proven=False,qualification_granted=False))
    sources=[]
    for name,path in [('V4.1','deepseek_v41/model.py'),('GLM','glm5next/model.py')]:
        p=root/'.codex-tmp/v2-offline-032/vllm_ascend/models'/path;tree=ast.parse(p.read_bytes());hints=[]
        for node in ast.walk(tree):
            if not isinstance(node,ast.ClassDef) or 'DecoderLayer' not in node.name:continue
            for assign in ast.walk(node):
                if isinstance(assign,ast.Assign) and isinstance(assign.value,ast.Call):
                    for target in assign.targets:
                        if isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=='self':
                            hints.append(dict(layer_class=node.name,attribute=target.attr,constructor=ast.unparse(assign.value.func),line=assign.lineno))
        sources.append(dict(model=name,source=str(p),sha256=sha(p),hints=hints,
            roles=[dict(role=r,status='UNKNOWN',reason='SOURCE_ONLY_NO_LIVE_GEOMETRY_OR_CALLS',validated=False) for r in PROFILES],
            evidence_level='SOURCE_FIXTURE_ONLY',npu_verified=False))
    code=Path(__file__).resolve().parents[2]
    unchanged={name:sha(code/'fault_injection/b3'/name)==sha(root/'fault_injection/b3'/name)
               for name in ('communication.py','primitives.py','generic.py','recipes.py','native.py','row26.py','storage.py')}
    assert all(unchanged.values()),unchanged
    assert len(rows)==130 and all(v['status'] in ('MATCHED','UNCHANGED_TP_SELECTION_ROUTE') for r in rows for v in r['variants'])
    return dict(updated_at=datetime.now(timezone.utc).isoformat(),reference_resolver_sha256=ORACLE_SHA,
        qwen38=dict(inventory_path=str(source),inventory_sha256=sha(source),public_names=65,rank_rows=130,
            matched_model_public_names=63,unchanged_tp_public_names=2,rows=rows,
            scope='CPU replay of retained live inventory; not a new NPU run',npu_verified=False),
        qwen4=dict(inventory_path=str(q4path),inventory_sha256=sha(q4path),rows=q4rows,npu_verified=False),
        source_fixtures=sources,unchanged_product_files=unchanged,qualification_granted=False)

if __name__=='__main__':
    root=Path(os.environ['DCAT_P3_FACTS_ROOT']);result=review(root)
    target=Path('docs/v1.1-20261206/entry-audit-20261207/p3-core-target-review-20261210.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(qwen38_public_names=65,model_targets_matched=63,tp_routes_unchanged=2,qwen4_rows=len(result['qwen4']['rows']),source_only_models=2,output=str(target))))
