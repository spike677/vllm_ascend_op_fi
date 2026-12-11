"""Bind official/archived metadata to actual registries; never execute model code."""
import hashlib
import json
from pathlib import Path
import zipfile
from framework_analysis.sources import SourceTree
from framework_analysis.graph import graph
from framework_analysis.graph_composition import compose
from prepare_p3_static_sources import SOURCE,LOCAL
from generate_p3_framework_read_rules import IMAGES
from build_model_runner_graphs_v3 import RUNNERS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())


def select(entry):
    candidates=entry['candidates']
    chosen=[c for c in candidates if c['origin']=='ascend'] or candidates
    if len(chosen)!=1 or chosen[0].get('conditions'):
        raise ValueError('A4_REGISTRATION_CONDITIONAL_OR_AMBIGUOUS')
    return chosen[0]


def metadata():
    historic=read(ROOT/'docs/worker_core_v1/deepseek_v41_metadata_20261121.json')
    variants={}
    for kind in ('w4a8','w8a8'):
        source=Path(historic[kind]['metadata_directory']);manifest=read(source/'metadata-manifest.json')
        refs=[]
        for name in ('config.json','quant_model_description.json'):
            record=next(r for r in manifest['files'] if r['path']==name)
            assert sha(source/name)==record['sha256'],'A4_ARCHIVED_METADATA_DRIFT'
            refs.append(dict(path=str(source/name),sha256=record['sha256'],source_url=record['source_url'],revision=record['revision']))
        cfg=read(source/'config.json')
        assert cfg['architectures']==['DeepseekV41ForCausalLM']
        variants[kind]=dict(config=cfg,evidence=refs,quantization=kind)
    assert variants['w4a8']['config']==variants['w8a8']['config']
    public=OUT/'glm51-public-metadata';receipt=read(public/'receipt.json')
    assert sha(public/'config.json')==receipt['sha256'],'A4_PUBLIC_METADATA_DRIFT'
    glm=read(public/'config.json')
    assert glm['architectures']==['GlmMoeDsaForCausalLM'] and glm['model_type']=='glm_moe_dsa'
    return dict(deepseek_v41=dict(config=variants['w4a8']['config'],artifact_variants=variants,
        identity_scope='SHA-verified archived community metadata; deployment artifact not asserted'),
        glm51=dict(config=glm,evidence=[dict(path=str(public/'config.json'),**receipt)],
        identity_scope='fixed official repository config; no claim of deployed weights or quantization'))


def main():
    models=metadata();records={};payloads={}
    for name,meta in models.items():
        arch=meta['config']['architectures'][0]
        for image in ('026','qwen4'):
            discovery=read(ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'discovery.json')
            entry=next((e for e in discovery['architectures'] if e['architecture']==arch),None)
            key=name+'-'+image
            if entry is None:
                records[key]=dict(status='ARCHITECTURE_NOT_REGISTERED',architecture=arch,
                    registry_evidence=discovery.get('registry_sources',[]),fault_prediction_created=False)
                continue
            chosen=select(entry);tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
            assert sha(SOURCE/image/chosen['path'])==chosen['sha256']
            root=chosen['implementation'].replace(':','.')
            model=graph(tree,root,class_budget=256,patches=discovery['patches']);model['image_digest']=IMAGES[image]
            runtime=graph(tree,RUNNERS[image],class_budget=128,patches=discovery['patches']);runtime['image_digest']=IMAGES[image]
            merged=compose(model,[runtime]);raw=(json.dumps(merged,sort_keys=True,separators=(',',':'))+'\n').encode()
            payloads[key+'.json']=raw
            records[key]=dict(status='METADATA_REGISTRY_GRAPH_JOINED_NOT_PREDICTED',architecture=arch,
                implementation=root,registration=chosen,all_registration_candidates=entry['candidates'],
                plugin_assumption='ascend_model enabled; conditional patch activation reviewed separately',
                graph_sha256=hashlib.sha256(raw).hexdigest(),calls=len(merged['calls']),classes=len(merged['classes']),
                source_files=len(merged['source_files']),unresolved=merged['unresolved'],
                metadata=meta,model_executed=False,qualification_granted=False)
    archive=OUT/'a4-corrected-identity-graphs-20261212.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in payloads.items():z.writestr(name,raw)
    result=dict(status='IDENTITY_INPUT_CORRECTION_NOT_A4_FREEZE',models=records,
        archive=dict(path=archive.name,sha256=sha(archive)),v1_v2_preserved=True,
        previous_glm5next_correspondence='REJECTED_BY_OFFICIAL_CONFIG',qualification_granted=False)
    (OUT/'a4-corrected-identities-20261212.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:{n:v for n,v in x.items() if n in ('status','implementation','calls','classes','source_files')} for k,x in records.items()}))


if __name__=='__main__':main()
