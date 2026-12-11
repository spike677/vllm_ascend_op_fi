"""Audit the inherited gate against named historical observations, without scoring.

Legacy MATCHED proofs are inspected rather than promoted to v3 semantic joins.
Role-only trials never count as all variants. Refusals are comparable only when
the review explicitly proves no write; incomplete/error observations stay open.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOC/'weekend-20261211'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def observation(row):
    if row.get('status')=='PASSED':return 'OBSERVED_OPEN'
    if row.get('status')=='INDEPENDENTLY_PASSED' and row.get('same_instance_bitwise_restored') is True and row.get('audit_zero') is True:return 'OBSERVED_OPEN'
    if row.get('status')=='REFUSED' and row.get('unchanged_before_arm') is True:return 'OBSERVED_CLOSED_BEFORE_WRITE'
    return 'INCOMPLETE_OBSERVATION'


def proof_quality(wiring):
    if not wiring:return 'NO_ROLE_WIRING'
    if 'source_review_sha256' not in wiring:return 'LEGACY_SHARED_M1_NOT_V3_SEMANTIC_JOIN'
    return 'V3_SOURCE_JOIN'


def attribute(row,correction):
    code=row.get('code') or ' '.join(str(r.get('code')) for r in row.get('rank_rejections',[]))
    if 'M2_VARIANT_COMPOSITION_REVIEW_REQUIRED:None' in code:return 'ADAPTER_DEFECT_RUNTIME_VARIANT_NAME_OMITTED'
    if 'M2_QSA_QUANT_PARENT_COHORT_CHANGED' in code:return 'ADAPTER_DEFECT_RAW_CONFIG_LABEL_USED_FOR_NORMALIZED_QSA_COHORT'
    if 'M2_COMPONENT_IMPLEMENTATION_UNREVIEWED' in code and 'quantization/method_adapters.py' in code:return 'ADAPTER_DEFECT_QUANT_DISPATCH_SOURCE_PIN_OMITTED'
    if 'M2_COMPONENT_CLASS_ADAPTER_REQUIRED:decoder.mlp_output:vllm.models.qwen4_exp.amd.model.Qwen4ExpSparseMoeBlock' in code:return 'ADAPTER_DEFECT_QWEN_MOE_IMPLEMENTATION_DECLARATION_OMITTED'
    if 'shard_indices' in code:return 'ADAPTER_DEFECT_SAMPLER_ROUTED_THROUGH_HEAD_GUARD'
    if "['unique_boundary']" in code:return 'ADAPTER_DEFECT_SHARED_ROTARY_OBJECT_VS_DISTINCT_PARENT'
    if correction:return 'PREDICTOR_LEGACY_WIRING_OVERGENERALIZATION'
    return 'REQUIRES_SOURCE_ATTRIBUTION'


def semantic_result(quality, actual, correction, *, predicted=None, attribution=None):
    if correction is not None:
        closed=correction['prediction']['state']=='EXPECTED_CLOSED'
        return 'V3_SOURCE_NEGATIVE' if closed else 'V3_SOURCE_CORRECTION',closed and actual=='OBSERVED_CLOSED_BEFORE_WRITE'
    if actual=='INCOMPLETE_OBSERVATION':return quality,False
    if quality!='V3_SOURCE_JOIN':return quality,False
    agreement=((predicted=='TRIAL_ELIGIBLE' and actual=='OBSERVED_OPEN') or
               (predicted=='NOT_TRIAL_ELIGIBLE' and actual=='OBSERVED_CLOSED_BEFORE_WRITE'))
    explained=bool(attribution and attribution.startswith('ADAPTER_DEFECT_'))
    return quality,agreement or explained


def variant_rule(rule,wiring):
    return dict(rule,protocols=wiring['protocols']) if wiring.get('protocols') else rule


def main(product):
    product=Path(product);sys.path.insert(0,str(product))
    from fault_injection.b3.composition_gate import from_protocols,patterns_for_role,ADAPTERS
    from fault_injection.b3.recipes import recipe
    spec=importlib.util.spec_from_file_location('calibration_rules',product/'fault_injection/b3/component_rules.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    registry=module.REGISTRY
    correction_path=OUT/'qwen-calibration-negative-semantic-review-v3.json'
    corrections={}
    if correction_path.exists():
        from framework_analysis.composition_v3 import compile_prediction
        from fault_injection.b3.composition_prediction import predict
        from prepare_p3_static_sources import SOURCE
        data=json.loads(correction_path.read_bytes());meta=data['archive']
        assert Path(meta['path']).name==meta['path']
        archive=OUT/meta['path'];assert sha(archive)==meta['sha256'],'CALIBRATION_ARCHIVE_DRIFT'
        specs=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
        definitions={c['id']:c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']}
        with zipfile.ZipFile(archive) as z:
            for r in data['results']:
                raw=z.read(r['model']+'.json');assert hashlib.sha256(raw).hexdigest()==meta['graphs'][r['model']]
                graph=json.loads(raw)
                for relative,expected in graph['source_files'].items():assert sha(SOURCE/r['image']/relative)==expected,'CALIBRATION_SOURCE_DRIFT'
                for ref in r['context']['evidence']:
                    assert sha(Path(ref['path']))==ref['sha256'],'CALIBRATION_CONTEXT_DRIFT'
                rebuilt=compile_prediction(definitions[r['internal_name']],graph,specs,r['review'],ADAPTERS,predict,r['context'])
                assert rebuilt==r['prediction'],'CALIBRATION_PREDICTION_DRIFT'
                corrections[r['model'],r['image'],r['internal_name']]=r
    contracts={r['internal_name']:r for r in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']}
    by_public={}
    for c in contracts.values():by_public.setdefault(c['public_name'],[]).append(c['internal_name'])
    images={v['profile']:(k,v) for k,v in registry['images'].items()}
    model_classes={'qwen38':'vllm_ascend.models.qwen3_5_vl.AscendQwen3_5ForConditionalGeneration',
                   'qwen4':'vllm_ascend.models.qwen4_exp.model.AscendQwen4ExpForConditionalGeneration'}
    rows=[];excluded=[];inputs={}
    # Each independent review retains its exact source manifest and test kind.
    # Do not collapse old failures into later passes.
    for path in sorted(DOC.glob('p3-w*-independent-review-*.json')):
        data=json.loads(path.read_bytes());context=data.get('context',{})
        image=context.get('profile',data.get('daily',{}).get('profile'));model=context.get('model','qwen38')
        if model not in model_classes or image not in images:continue
        inputs[path.name]=sha(path)
        digest,entry=images[image];model_class=model_classes[model]
        if image=='026' and model=='qwen38':model_class='vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration'
        named=data.get('roles',{})
        packets=[]
        for index,row in enumerate(named.get('results',[])):
            if row.get('internal_name'):
                packets.append((row,f'/roles/results/{index}',named.get('coverage_kind','NAMED_REPRESENTATIVE')))
        for public,row in data.get('daily',{}).get('results',{}).items():
            matches=by_public.get(public,[])
            if len(matches)==1:
                packets.append((dict(row,public_name=public,internal_name=matches[0]),'/daily/results/'+public,'NAMED_DAILY_CYCLE'))
            else:excluded.append(dict(window=data['window'],public_name=public,reason='PUBLIC_NAME_NOT_UNIQUE_VARIANT'))
        if not packets:
            excluded.append(dict(window=data.get('window'),reason='ROLE_OR_OTHER_GRANULARITY',path=path.name))
            continue
        for row,pointer,test_kind in packets:
            name=row.get('internal_name');contract=contracts.get(name)
            if contract is None:
                excluded.append(dict(window=data['window'],internal_name=name,reason='OUTSIDE_CURRENT_CONTRACT_SET'));continue
            role=contract['role'];rule=entry['roles'].get(role)
            wiring=entry.get('model_role_wiring',{}).get(model_class,{}).get(role,{})
            wiring=wiring.get('variant_wiring',{}).get(name,wiring)
            quality=proof_quality(wiring)
            gate=None
            if rule:
                gate=from_protocols(recipe(name)[0],variant_rule(rule,wiring),model_evidence=wiring.get('source_evidence',[]),
                    patterns=patterns_for_role(role),adapters=ADAPTERS,sharing_proven=bool(wiring.get('conditions')),
                    targets_unique=bool(wiring.get('conditions')),model_wiring=wiring)
            predicted='TRIAL_ELIGIBLE' if gate and gate['eligible_for_role_trial'] else 'NOT_TRIAL_ELIGIBLE'
            actual=observation(row)
            contradiction=predicted=='TRIAL_ELIGIBLE' and actual=='OBSERVED_CLOSED_BEFORE_WRITE'
            correction=corrections.get((model,image,name))
            cause=attribute(row,correction) if contradiction else None
            semantic,complete=semantic_result(quality,actual,correction,predicted=predicted,attribution=cause)
            rows.append(dict(window=data['window'],image=image,model=model,internal_name=name,public_name=row.get('public_name'),
                role=role,source_manifest_sha256=data.get('source_manifest_sha256'),
                test_kind=test_kind,represents_only_this_named_variant=True,
                evidence=dict(path=path.name,sha256=inputs[path.name],pointer=pointer,receipt_sha256=row.get('receipt_sha256')),
                inherited_gate=predicted,proof_quality=quality,observed=actual,refusal=row.get('code'),
                contradiction=contradiction,
                attribution=cause,
                reviewed_correction=dict(path=correction_path.name,sha256=sha(correction_path),
                    prediction=correction['prediction']['state'],confidence=correction['prediction']['confidence'],
                    reasons=correction['prediction']['reasons']) if correction else None,
                semantic_review=semantic,v3_calibration_complete=complete,
                qualification_granted=False))
    summary={}
    for row in rows:
        key=row['image']+'/'+row['model'];s=summary.setdefault(key,Counter())
        s['named_observations']+=1;s[row['observed']]+=1;s[row['proof_quality']]+=1
        s['inherited_gate_contradictions']+=int(row['contradiction'])
        s['v3_calibration_complete']+=int(row['v3_calibration_complete'])
        if row['semantic_review']!=row['proof_quality']:s[row['semantic_review']]+=1
    result=dict(schema='dcat.v3.retrospective-gate-audit.v1',status='CALIBRATION_IN_PROGRESS',
        prospective_accuracy=None,prospective_scoring=False,
        note='Inherited static trial gates are not final enable decisions. Blanket M1 references cannot substitute for five v3 semantic proofs; live guards correctly refused the recorded unsupported boundaries.',
        product_files={n:sha(product/n) for n in ('fault_injection/b3/component_rules.py','fault_injection/b3/composition_gate.py','fault_injection/b3/composition_prediction.py')},
        inputs=inputs,summary=summary,observations=rows,excluded=excluded,qualification_granted=False)
    path=OUT/'v3-retrospective-inherited-gate-audit.json';path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('product');main(parser.parse_args().product)
