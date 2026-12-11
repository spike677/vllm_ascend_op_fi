"""A separate prospective freeze with composition and per-fault conditions."""
import ast,hashlib,json,zipfile
from pathlib import Path
from framework_analysis.composition import CONDITIONS,assess
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OLD=DOC/'cross-architecture-predictions-20261211'
PILOT=DOC/'framework-pilot-20261211'
OUT=DOC/'composition-predictions-v1-20261211'
C=ROOT/'.codex-tmp/contracts-candidates/p3-core-m3-r2-20261211'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def main():
    assert not OUT.exists() or not any(OUT.iterdir()),'FROZEN_VERSION_EXISTS'
    OUT.mkdir(exist_ok=True)
    adapters={
      'quant':dict(declared_patterns=['dq_qmm_one_to_one','prepared_input_one_to_one','shared_dq_full_and_prefix'],files=['quant.py','prepared_runtime.py','shared_prepared_runtime.py']),
      'norm':dict(declared_patterns=['plain_norm','add_norm'],files=['runtime.py','primitives.py']),
      'logits':dict(declared_patterns=['lm_head_to_sampler'],files=['runtime.py']),
      'paged_kv':dict(declared_patterns=['slot_mapping_paged_full_attention'],files=['kv_slot_access.py','kv_reader_fragment.py']),
    }
    manifest=read(C/'source-manifest.json')
    for value in adapters.values():
        refs=[]
        for name in value.pop('files'):
            path='fault_injection/b3/'+name
            assert path in manifest,path
            refs.append(dict(path=path,sha256=manifest[path]))
        value.update(evidence=refs,status='IMPLEMENTED_PATTERN; DEPLOYMENT_ROLE_TRIAL_REQUIRED')
    write(OUT/'adapter-patterns.json',adapters)
    inputs=[(p.stem,p) for p in sorted((OLD/'predictions').glob('*.json'))]
    inputs.append(('deepseek_v41',PILOT/'predictions/deepseek_v41.json'))
    summary=[];trees={}
    for key,path in inputs:
        old=read(path);is_v2=key.startswith('v2lite');stack='026' if '-026-' in key else 'qwen4'
        if stack not in trees:trees[stack]=SourceTree(SOURCE/stack,read(LOCAL/stack/'manifest.json')['files'])
        source=trees[stack]
        if key=='deepseek_v41':
            model=read(PILOT/'model_profiles/deepseek_v41.json');graphpath=model['graph_path']
            with zipfile.ZipFile(PILOT/'component-graphs.zip') as z:graph=json.loads(z.read(graphpath))
        else:
            graphpath=old['graph_path']
            with zipfile.ZipFile(OLD/'source-prediction-inputs.zip') as z:graph=json.loads(z.read(graphpath))
        semantic=[]
        if is_v2:
            for symbol in ('DeepseekV2DecoderLayer.__init__','DeepseekV2DecoderLayer.forward','DeepseekV2ForCausalLM.__init__','DeepseekV2ForCausalLM.compute_logits'):
                semantic.append(evidence(source,'vllm.model_executor.models.deepseek_v2.'+symbol))
        unresolved_mapping=[] if is_v2 else (['GLM-5.1 to Glm5Next registry/config mapping unconfirmed'] if key.startswith('glm') else ['Actual DeepSeek V4.1 deployment config/quantization/patch activation unconfirmed'])
        rows=[]
        for prior in old['variants']:
            role=prior['component_role'];norm='norm' in role;logits=role=='decoder.logits'
            if norm:patterns=[dict(adapter='norm',pattern=x) for x in ('plain_norm','add_norm')]
            elif logits:patterns=[dict(adapter='logits',pattern='lm_head_to_sampler')]
            elif 'quant_projection' in role:patterns=[dict(adapter='quant',pattern='MODEL_QUANT_FLOW_UNCONFIRMED')]
            elif 'key' in role:patterns=[dict(adapter='paged_kv',pattern='MLA_OR_SPARSE_CACHE_NOT_PAGED_FULL_ATTENTION')]
            else:patterns=[dict(adapter='missing',pattern='ROLE_COMPOSITION_REVIEW_REQUIRED:'+role)]
            # Current MLA provider deliberately admits three initial recipes.
            # Do not predict every recognized Norm/logits recipe as available.
            reuse_candidate=is_v2 and bool(prior['matched_components']) and prior['internal_name']=='b3.row18.norm_output'
            checks={condition:dict(state='MATCHED' if reuse_candidate else 'UNKNOWN',
                evidence=semantic if reuse_candidate else prior['matched_components'],
                basis=('Source decoder calls ordinary/residual Norm and lm_head logits; existing component boundary, call-local output and standard cleanup contract' if reuse_candidate else 'Component-name discovery alone does not prove this condition')) for condition in CONDITIONS}
            branches=[] if reuse_candidate else ['Relevant configuration/activation/dataflow branch not yet resolved for this fault']
            row=dict(row=prior['row'],public_name=prior['public_name'],internal_name=prior['internal_name'],component_role=role,
                components=prior['matched_components'],composition_patterns=patterns,conditions=checks,
                unresolved_dynamic_branches=branches,unconfirmed_correspondence=unresolved_mapping,
                support_prediction='EXPECTED_EXISTING_PRIMITIVE_REUSE_AFTER_ROLE_POLICY_BINDING' if reuse_candidate else 'NOT_OPEN_PENDING_COMPOSITION_ADAPTATION',
                reusable_fault_primitives=[prior['internal_name']] if prior['matched_components'] else [],
                expected_new_code=dict(unit='estimated added/changed source lines; shared work counted once, not per fault',
                    role_mapping=[80,180] if reuse_candidate else [100,300],
                    component_adapter=[0,0] if reuse_candidate else [150,600],
                    framework_access=[0,80] if reuse_candidate else [80,300],
                    reason='Pre-test engineering estimate, not measured code. Unknown combinations may require redesign.'),
                fidelity=prior['fidelity'],runtime_trial='NOT_RUN',open=False)
            row['static_gate']=assess(row,adapters)
            row['missing_components_or_proofs']=row['static_gate']['missing']+unresolved_mapping
            rows.append(row)
        result=dict(schema='dcat.frozen-composition-prediction.v1',id=key,implementation=old['implementation'],image_digest=old['image_digest'],
            previous_proposal=dict(path=str(path.relative_to(ROOT)).replace('\\','/'),sha256=sha(path)),
            candidate_source_manifest_sha256=sha(C/'source-manifest.json'),
            component_inventory=graph['classes'],composition_inventory=[dict(role=r['component_role'],patterns=r['composition_patterns']) for r in rows],
            faults=rows,unconfirmed_correspondence=unresolved_mapping,source_semantic_evidence=semantic,
            model_deployment_config_sha256=old.get('deployment_config_sha256'),
            prediction_frozen_before_new_runtime_results=True,runtime_results=[],prediction_accuracy=None,
            scoring='Use this original v1 for prospective scoring, exact fault/role/config coverage. Later versions scored separately. Qwen retrospective results excluded.',
            execution_scope='BLUE_A2_V2_LITE_AFTER_PROFILE_POLICY_IMPLEMENTED' if is_v2 else 'STATIC_ONLY_BLUE; SUITABLE_YELLOW_ENVIRONMENT_REQUIRED',
            qualification_granted=False)
        write(OUT/(key+'.json'),result)
        summary.append(dict(id=key,faults=len(rows),trial_candidates=sum(r['static_gate']['eligible_for_role_trial'] for r in rows),open=0))
    write(OUT/'summary.json',dict(models=summary,new_runtime_results_obtained=False,
        frozen_version='composition-predictions-v1',status='PROSPECTIVE_FREEZE; RUNTIME_POLICY_NOT_YET_IMPLEMENTED',
        earlier_component_proposals='retained; incomplete under the supplemental constraints; not the scoring baseline'))
    write(OUT/'SHA256SUMS.json',{p.name:sha(p) for p in sorted(OUT.glob('*.json'))})
    print(json.dumps(summary))

if __name__=='__main__':main()
