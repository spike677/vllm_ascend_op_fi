"""Freeze prospective source predictions before cross-architecture NPU work."""
import ast,hashlib,json,zipfile
from pathlib import Path
from framework_analysis.support import predict

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'.codex-tmp/v2lite-prediction-20261211'
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/cross-architecture-predictions-20261211'
CANDIDATE=ROOT/'.codex-tmp/contracts-candidates/p3-core-m3-r2-20261211'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def main():
    assert not OUT.exists(),'PREDICTION_FREEZE_EXISTS'
    OUT.mkdir()
    path=CANDIDATE/'source/fault_injection/b3/component_rules.py'
    manifest=read(CANDIDATE/'source-manifest.json')
    assert sha(path)==manifest['fault_injection/b3/component_rules.py']
    registry=next(ast.literal_eval(n.value) for n in ast.parse(path.read_bytes()).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REGISTRY' for t in n.targets))
    catalogue=read(ROOT/'docs/v1.1-20261206/entry-audit-20261207/p3-base65-catalogue-20261210.json')
    archive={};rows=[]
    for stack in ('026','qwen4'):
        summary=read(INPUT/stack/'summary.json')
        archive[stack+'/discovery.json']=(INPUT/stack/'discovery.json').read_bytes()
        for entry in summary['graphs']:
            graphpath=INPUT/stack/entry['path'];assert sha(graphpath)==entry['sha256']
            graph=read(graphpath);archive[stack+'/'+entry['path']]=graphpath.read_bytes()
            prediction=predict(graph,catalogue,registry,summary['image_digest'])
            key=('v2lite' if entry['architecture']=='DeepseekV2ForCausalLM' else 'glm5next')+'-'+stack+'-'+Path(entry['path']).stem
            prediction.update(prediction_frozen_before_npu=True,runtime_validation_performed=False,
                candidate_source_manifest_sha256=sha(CANDIDATE/'source-manifest.json'),component_registry_sha256=sha(path),
                graph_sha256=sha(graphpath),graph_path=stack+'/'+entry['path'],
                deployment_config_sha256=sha(INPUT/'config.json') if key.startswith('v2lite') else None,
                identity_scope='ACTUAL_V2_LITE_CONFIG' if key.startswith('v2lite') else 'GLM5NEXT_SOURCE_FAMILY_ONLY; ACTUAL_GLM_DEPLOYMENT_CONFIG_REQUIRED')
            write(OUT/'predictions'/(key+'.json'),prediction)
            profile=dict(schema='dcat.auto-composed-profile-proposal.v1',status='UNREVIEWED_AUTO_COMPOSED_PENDING_BOUNDARY_REVIEW',
                implementation=graph['root'],image_digest=summary['image_digest'],graph_sha256=sha(graphpath),
                component_candidates=[dict(role=r['component_role'],internal_name=r['internal_name'],matches=r['matched_components'])
                    for r in prediction['variants'] if r['matched_components']],
                unsupported_components=[dict(role=r['component_role'],internal_name=r['internal_name'],reason=r['prediction'])
                    for r in prediction['variants'] if not r['matched_components']],
                executable=False,requires_role_trial_before_enable=True,qualification_granted=False,
                remaining=['semantic producer/consumer and source-bound role review','compile role-specific automatic-composition policy','all-worker runtime binding and role trials'])
            write(OUT/'profiles'/(key+'.json'),profile)
            rows.append(dict(id=key,architecture=entry['architecture'],classes=entry['classes'],calls=entry['calls'],
                predicted=prediction['counts'],runtime_validated=0,prediction_accuracy=None))
    for name in ('config.json','quant_model_description.json','receipt.json'):
        archive['v2lite-input/'+name]=(INPUT/name).read_bytes()
    with zipfile.ZipFile(OUT/'source-prediction-inputs.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(archive.items()):
            info=zipfile.ZipInfo(name,(2026,12,11,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,data)
    write(OUT/'summary.json',dict(rows=rows,npu_tests_started=False,qualification_granted=False,
        historical_knowledge='V2-Lite had historical 18/22/39 tests; this is a prospective test of the new composition policy, not an architecture-blind experiment.',
        six_stages=dict(discovered=True,parsed='PARTIAL_STATIC_GRAPH',ascend_integrated='RUNTIME_PATCH_ACTIVATION_UNPROVEN',
            components_extracted='SOURCE_CANDIDATES',faults_mappable='BOUNDARY_REVIEW_REQUIRED',npu_verified=False)))
    write(OUT/'SHA256SUMS.json',{str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(dict(path=str(OUT),predictions=len(rows),input_zip_sha256=sha(OUT/'source-prediction-inputs.zip'))))

if __name__=='__main__':main()
