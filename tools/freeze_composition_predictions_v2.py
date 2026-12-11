"""Prospective v2: import the exact product gate and compiled role proofs."""
import argparse,hashlib,importlib.util,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OLD=DOC/'composition-predictions-v1-20261211'
OUT=DOC/'composition-predictions-v2-20261211'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def missing_chain(role):
    if role.startswith('vision.'):return 'MODEL_HAS_NO_VISUAL_TOWER'
    if role=='attention.new_key_all_layers':return 'MLA_COMPRESSED_CACHE_WRITER_READER_AND_REQUEST_SLOT_ADAPTER_REQUIRED'
    if role=='attention.full_attention_backend':return 'MLA_ATTENTION_BACKEND_OUTPUT_AND_CONSUMER_PROTOCOL_REQUIRED'
    if role=='attention.rope':return 'MLA_ROPE_SLICE_AND_FUSED_READER_CHAIN_REVIEW_REQUIRED'
    if role=='attention.output_projection':return 'MLA_OUTPUT_PROJECTION_WEIGHT_REPRESENTATION_REVIEW_REQUIRED'
    if role=='tp.collective_buffers':return 'ACTUAL_TP_GROUP_AND_ALL_WORKER_CONTROL_ROSTER_REQUIRED'
    if role=='sampler.exponential_noise':return 'ACTUAL_RUNNER_SAMPLER_NOISE_OPERAND_PROTOCOL_REQUIRED'
    if role=='decoder.dynamic_quant_projection':return 'MLA_ABSORBED_PROJECTION_AND_MOE_QUANT_CONSUMER_CHAIN_REVIEW_REQUIRED'
    if role=='decoder.local_column_projection':return 'LOCAL_COLUMN_SHARD_AND_ABSORBED_WEIGHT_REPRESENTATION_REVIEW_REQUIRED'
    if role=='decoder.native_residual_projection':return 'NATIVE_ACTUAL_GEOMETRY_AND_RESIDUAL_QMM_JOIN_REQUIRED'
    return 'DENSE_SHARED_EXPERT_AND_ROUTED_MOE_BOUNDARIES_REQUIRE_SEPARATE_REVIEW'


def predict(prior,image,implementation,gate,unconfirmed):
    role=prior['component_role'];rule=image['roles'].get(role,{'protocols':[]})
    wiring=image.get('model_role_wiring',{}).get(implementation.replace(':','.'),{}).get(role)
    if wiring is None:
        wiring=dict(conditions={},source_evidence=[],unconfirmed_correspondence=unconfirmed)
    else:wiring=dict(wiring,unconfirmed_correspondence=unconfirmed)
    result=gate.from_protocols({'scope':role},rule,model_evidence=wiring['source_evidence'],
        patterns=gate.patterns_for_role(role),adapters=gate.ADAPTERS,
        sharing_proven=bool(wiring['conditions']),targets_unique=bool(wiring['conditions']),model_wiring=wiring)
    facts=result['facts'];facts.update(public_name=prior['public_name'],internal_name=prior['internal_name'])
    # The same pure function is called at live preparation; no recipe allowlist.
    checked=gate.assess(facts,gate.ADAPTERS)
    assert checked['eligible_for_role_trial']==result['eligible_for_role_trial']
    missing=list(checked['missing'])
    if not wiring['source_evidence']:missing.append(missing_chain(role))
    if unconfirmed:missing.extend(unconfirmed)
    return dict(row=prior['row'],public_name=prior['public_name'],internal_name=prior['internal_name'],
        component_role=role,conditions=facts['conditions'],composition_patterns=facts['composition_patterns'],
        static_gate=checked,missing_components_or_proofs=missing,
        runtime_requirements=wiring.get('runtime_requirements',[])+['bind actual component/provider sources','actual partitions across declared ranks','role trial with consumer and restoration proof'],
        fidelity=prior['fidelity'],runtime_trial='NOT_RUN',open=False,
        implementation_work=dict(shared_task_key=role,
            status='EXISTING_PROTOCOL_REUSE; ROLE_TRIAL_PENDING' if checked['eligible_for_role_trial'] else 'COMPONENT_OR_WIRING_REVIEW_PENDING',
            added_source_lines=[0,0] if checked['eligible_for_role_trial'] else None,
            reason='Compiled model-role evidence and component adapter already exist' if checked['eligible_for_role_trial'] else missing[-1],
            estimate_note='Unknown adapter work is not assigned an invented per-fault line range; shared role work counted once.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('product');p.add_argument('--preview',action='store_true');p.add_argument('--candidate');a=p.parse_args()
    product=Path(a.product);gate_path=product/'fault_injection/b3/composition_gate.py';rules_path=product/'fault_injection/b3/component_rules.py'
    gate=load(gate_path,'prediction_product_gate');registry=load(rules_path,'prediction_product_rules').REGISTRY
    out=ROOT/'.codex-tmp/composition-v2-preview' if a.preview else OUT
    if not a.preview:assert not out.exists(),'FROZEN_VERSION_EXISTS'
    out.mkdir(parents=True,exist_ok=a.preview)
    identity=dict(gate_sha256=sha(gate_path),component_registry_sha256=sha(rules_path))
    if not a.preview:
        assert a.candidate,'SEALED_CANDIDATE_REQUIRED'
        candidate=ROOT/'.codex-tmp/contracts-candidates'/a.candidate
        manifest=json.loads((candidate/'source-manifest.json').read_bytes())
        assert manifest['fault_injection/b3/composition_gate.py']==identity['gate_sha256']
        assert manifest['fault_injection/b3/component_rules.py']==identity['component_registry_sha256']
        for profile in ('026','qwen4'):
            check=json.loads((candidate/f'daily-install-{profile}-r3/check.json').read_bytes())
            assert check['status']=='PASSED' and check['source_manifest_sha256']==sha(candidate/'source-manifest.json')
        identity.update(candidate=a.candidate,source_manifest_sha256=sha(candidate/'source-manifest.json'))
    summary=[]
    for path in sorted(OLD.glob('*.json')):
        old=json.loads(path.read_bytes())
        if 'faults' not in old:continue
        unconfirmed=old.get('unconfirmed_correspondence',[])
        rows=[predict(r,registry['images'][old['image_digest']],old['implementation'],gate,unconfirmed) for r in old['faults']]
        result=dict(schema='dcat.frozen-composition-prediction.v2',id=old['id'],implementation=old['implementation'],image_digest=old['image_digest'],
            gate_identity=identity,previous_v1=dict(path=path.name,sha256=sha(path)),faults=rows,
            model_deployment_config_sha256=old.get('model_deployment_config_sha256'),
            unconfirmed_correspondence=unconfirmed,prediction_frozen_before_new_runtime_results=True,
            runtime_results=[],qualification_granted=False,scoring='Score original v1 and v2 separately against the same new runtime observations; no retrospective edits')
        write(out/path.name,result)
        summary.append(dict(id=old['id'],faults=len(rows),trial_candidates=sum(r['static_gate']['eligible_for_role_trial'] for r in rows),open=0))
    write(out/'summary.json',dict(models=summary,gate_identity=identity,new_runtime_results_obtained=False,
        status='PREVIEW_NOT_FROZEN' if a.preview else 'PROSPECTIVE_FREEZE; ROLE_TRIAL_REQUIRED'))
    write(out/'SHA256SUMS.json',{p.name:sha(p) for p in sorted(out.glob('*.json')) if p.name!='SHA256SUMS.json'})
    print(json.dumps(summary))

if __name__=='__main__':main()
