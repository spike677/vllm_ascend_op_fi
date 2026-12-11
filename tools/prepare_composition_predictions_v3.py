"""Recompile every reviewed variant before a separate prospective freeze.

This command only creates a preview. It cannot freeze incomplete model mapping,
invent negative predictions, update old versions, register L3 or switch LATEST.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile
from framework_analysis.composition_v3 import compile_facts,compile_prediction,digest
from prepare_p3_static_sources import SOURCE

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
REV=DOC/'weekend-20261211'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def graph_for(model,data,image):
    if data.get('corrected_exclusions'):
        bundle=data['graph_archive'];archive=REV/bundle['path']
        assert sha(archive)==bundle['sha256'],'PREVIEW_ARCHIVE_DRIFT'
        member=model+'-'+image+'.json';expected=bundle['members'][member]
    elif data.get('graph_archive'):
        archive=REV/data['graph_archive'];receipt=read(REV/data['graph_receipt'])
        assert sha(archive)==receipt['archive_sha256'],'PREVIEW_ARCHIVE_DRIFT'
        member=image+'.json';expected=receipt['graphs'][image]['sha256']
    elif model=='glm':
        archive=REV/'glm-source-graphs-r2.zip';receipt=read(REV/'glm-graph-r2-receipt.json')
        assert sha(archive)==receipt['archive']['sha256'],'PREVIEW_ARCHIVE_DRIFT'
        member=image+'/e6b10a0f5329bdeb3eb8.json';expected=receipt[image]['sha256']
    else:
        return graph_for(model,dict(graph_archive='v2lite-model-runner-graphs-v3.zip',graph_receipt='v2lite-model-runner-graphs-v3.json'),image)
    with zipfile.ZipFile(archive) as z:raw=z.read(member)
    assert hashlib.sha256(raw).hexdigest()==expected,'PREVIEW_GRAPH_MEMBER_DRIFT'
    g=json.loads(raw)
    for relative,h in g['source_files'].items():assert sha(SOURCE/image/relative)==h,'PREVIEW_FRAMEWORK_SOURCE_DRIFT'
    return g,dict(path=archive.name,sha256=sha(archive),member=member,member_sha256=expected)


def reviews_for(model):
    # Exact model prefix: glm51 packets must never enter the GLM-4 ledger.
    for path in sorted(REV.glob(model+'-*-semantic-review-v3.json')):
        yield path,read(path)
    if model in ('glm51','deepseek_v41'):
        path=REV/'a4-corrected-exclusions-20261212.json';data=read(path)
        yield path,dict(data,corrected_exclusions=True,results=[p for p in data['results'] if p['model']==model])


def require_coverage(rows,contracts):
    keys=[r['internal_name'] for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('PREVIEW_DUPLICATE_VARIANT')
    if set(keys)!=set(contracts):raise ValueError('PREVIEW_VARIANT_COVERAGE:'+str(sorted(set(contracts)-set(keys))))
    dynamic=[r for r in rows if r['state']=='DYNAMIC_BRANCH']
    if len(dynamic)/len(rows)>0.15:raise ValueError('PREVIEW_DYNAMIC_THRESHOLD')
    return dict(Counter(r['state'] for r in rows))


def main(product,out):
    product=Path(product).resolve();out=Path(out).resolve()
    assert not out.exists(),'PREVIEW_OUTPUT_EXISTS';out.mkdir(parents=True)
    sys.path.insert(0,str(product))
    from fault_injection.b3.composition_prediction import predict
    from fault_injection.b3.composition_gate import ADAPTERS,from_protocols,patterns_for_role
    from fault_injection.b3.recipes import recipe
    spec=importlib.util.spec_from_file_location('preview_v3_registry',product/'fault_injection/b3/component_rules.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);registry=module.REGISTRY
    contracts={c['id']:c for c in read(REV/'boundary-contracts-v3.json')['contracts']}
    base=read(DOC/'p3-component-specs-20261210.json')['entries'];summaries=[];records={};manifest={}
    for p in sorted((product/'fault_injection/b3').glob('*.py')):manifest[str(p.relative_to(product)).replace('\\','/')]=sha(p)
    write(out/'product-b3-manifest.json',manifest)
    for model in ('glm','v2lite','glm51','deepseek_v41'):
        rows={image:[] for image in ('026','qwen4')}
        for path,data in reviews_for(model):
            specs=list(base)
            if data.get('specification_supplement'):
                supplement=read(REV/data['specification_supplement']);assert supplement['base_sha256']==digest(base);specs+=supplement['entries']
            graphs={}
            for packet in data['results']:
                image=packet['image'];contract=contracts[packet['internal_name']];review=packet['review'];context=packet.get('context')
                if image not in graphs:graphs[image]=graph_for(model,data,image)
                g,graph_identity=graphs[image]
                if context:
                    for ref in context['evidence']:
                        original=Path(ref['path']);assert sha(original)==ref['sha256'],'PREVIEW_CONTEXT_DRIFT'
                        if ref.get('kind')=='product_implementation':
                            tail=str(original).replace('\\','/').split('/fault_injection/',1)[1]
                            assert sha(product/'fault_injection'/tail)==ref['sha256'],'PREVIEW_PRODUCT_CONTEXT_DRIFT'
                facts=compile_facts(contract,g,specs,review,context)
                if 'facts' in packet:assert facts==packet['facts'],'PREVIEW_FACT_DRIFT'
                prediction=compile_prediction(contract,g,specs,review,ADAPTERS,predict,context)
                if isinstance(packet.get('prediction'),dict):assert prediction==packet['prediction'],'PREVIEW_PREDICTION_DRIFT'
                runtime=None
                if prediction['state']=='EXPECTED_OPEN':
                    rules=registry['images'][g['image_digest']];role=contract['role']
                    wiring=rules['model_role_wiring'][g['root'].replace(':','.')][role]
                    if 'variant_wiring' in wiring:wiring=wiring['variant_wiring'][contract['id']]
                    assert contract['id'] in wiring['reviewed_internal_names'],'PREVIEW_RUNTIME_VARIANT_NOT_REVIEWED'
                    assert wiring['source_review_sha256']==sha(path),'PREVIEW_RUNTIME_REVIEW_DRIFT'
                    rule=rules['roles'][role]
                    if wiring.get('protocols'):rule=dict(rule,protocols=wiring['protocols'])
                    runtime=from_protocols(recipe(contract['id'])[0],rule,model_evidence=review['source_evidence'],patterns=patterns_for_role(role),adapters=ADAPTERS,sharing_proven=True,targets_unique=True,model_wiring=wiring)
                    assert runtime['eligible_for_role_trial']==prediction['static_gate']['eligible_for_role_trial'],'PREVIEW_RUNTIME_GATE_DISAGREEMENT'
                key=model+'-'+image+'/'+contract['id']+'.json'
                records[key]=dict(prediction=prediction,review=review,context=context,graph_identity=graph_identity,source_review=dict(path=path.name,sha256=sha(path)),runtime_static_gate=runtime)
                rows[image].append(dict(internal_name=contract['id'],public_name=contract['public_name'],role=contract['role'],state=prediction['state'],confidence=prediction['confidence'],fidelity=prediction['fidelity'],conditions={k:dict(state=v['state'],reason=v.get('reason')) for k,v in prediction['conditions'].items()},branches=prediction['branches'],runtime_requirement=prediction['runtime_requirement'],coverage=prediction['coverage'],proof_member=key,proof_sha256=digest(records[key]),qualification_granted=False))
        if model=='deepseek_v41':
            from v41_registry_exclusion_v3 import registry_proof,predict_unavailable
            meta=read(REV/'a4-corrected-identities-20261212.json')['models']['deepseek_v41-qwen4']['metadata']
            proof=registry_proof(meta['config']);assert not rows['026']
            write(out/'deepseek_v41-026-environment-proof.json',proof)
            for contract in contracts.values():
                prediction=predict_unavailable(contract,proof,predict,ADAPTERS)
                key=model+'-026/'+contract['id']+'.json'
                records[key]=dict(prediction=prediction,environment_proof=proof,graph_identity=None,runtime_static_gate=prediction['static_gate'])
                rows['026'].append(dict(internal_name=contract['id'],public_name=contract['public_name'],role=contract['role'],state=prediction['state'],confidence=prediction['confidence'],fidelity=prediction['fidelity'],conditions={k:dict(state=v['state'],reason=v.get('reason')) for k,v in prediction['conditions'].items()},branches=[],runtime_requirement=prediction['runtime_requirement'],coverage=prediction['coverage'],proof_member=key,proof_sha256=digest(records[key]),qualification_granted=False))
        for image,items in rows.items():
            counts=require_coverage(items,contracts)
            model_config=(REV/'glm-metadata/config.json' if model=='glm' else REV/'glm51-public-metadata/config.json' if model=='glm51' else Path(meta['artifact_variants']['w4a8']['evidence'][0]['path']) if model=='deepseek_v41' else ROOT/'.codex-tmp/v2lite-prediction-20261211/config.json')
            identity=dict(model_config_sha256=sha(model_config),quantization=None if model in ('glm','glm51') else 'ascend W8A8 artifact',model_bytes_hashed=False)
            if model=='glm':identity['weight_header_sha256']=sha(REV/'glm-metadata/weight-headers.json')
            elif model=='v2lite':identity['quant_model_description_sha256']=sha(ROOT/'.codex-tmp/v2lite-prediction-20261211/quant_model_description.json')
            elif model=='glm51':identity.update(scope='official BF16 configuration; no CLI quantization override',metadata_receipt_sha256=sha(REV/'glm51-public-metadata/receipt.json'))
            else:identity.update(quantization='archived W4A8/W8A8; predictions common to both',scope=meta['identity_scope'],artifact_metadata=meta['artifact_variants'],environment_scope='native vLLM + ascend_model only; no external registration or remote code; sequence-parallel MoE disabled')
            write(out/(model+'-'+image+'.json'),dict(status='PREVIEW_NOT_FROZEN',model=model,image=image,identity=identity,deployment=dict(tp=2,eager=True,pipeline_parallel=1,data_parallel=1,pcp=1,dcp=1,speculative=False),rows=items,counts=counts,qualification_granted=False))
            summaries.append(dict(model=model,image=image,total=len(items),counts=counts,unknown_fraction=counts.get('DYNAMIC_BRANCH',0)/len(items),freeze_threshold_passed=True))
    archive=out/'proofs.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for key,record in sorted(records.items()):z.writestr(key,json.dumps(record,sort_keys=True,separators=(',',':'))+'\n')
    identity_gaps=[]
    write(out/'summary.json',dict(status='PREVIEW_NOT_FROZEN',models=summaries,model_identity_gaps=identity_gaps,proofs_sha256=sha(archive),product_b3_manifest_sha256=sha(out/'product-b3-manifest.json'),v1_v2_unchanged=True,new_runtime_results_obtained=False,all_four_models_ready=not identity_gaps,qualification_granted=False))
    write(out/'SHA256SUMS.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS.json'})
    print(json.dumps(dict(models=summaries,model_identity_gaps=len(identity_gaps),all_four_models_ready=not identity_gaps)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('product');p.add_argument('output');a=p.parse_args();main(a.product,a.output)
