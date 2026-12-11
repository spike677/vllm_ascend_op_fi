"""Review inherited sampler and standard TP chains, without granting DSA/EP."""
import copy
import hashlib
import json
import zipfile
from build_glm51_head_review_v3 import OUT,read,sha,check_inheritance
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.graph_composition import compose
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main(kind):
    assert kind in ('sampling','collective')
    identity=read(OUT/'a4-corrected-identities-20261212.json')
    corrected=OUT/identity['archive']['path'];assert sha(corrected)==identity['archive']['sha256']
    donor=read(OUT/('v2lite-'+kind+'-semantic-review-v3.json'))
    old_archive=OUT/donor['graph_archive'];old_receipt=read(OUT/donor['graph_receipt'])
    assert sha(old_archive)==old_receipt['archive_sha256']
    cfg=read(OUT/'glm51-public-metadata/config.json')
    assert cfg['architectures']==['GlmMoeDsaForCausalLM'] and cfg['dtype']=='bfloat16'
    specs=read(OUT.parent/'p3-component-specs-20261210.json')['entries']
    contracts={c['id']:c for c in read(OUT/'boundary-contracts-v3.json')['contracts']}
    results=[];payloads={};graphs={}
    with zipfile.ZipFile(corrected) as z,zipfile.ZipFile(old_archive) as old:
        for image in ('026','qwen4'):
            raw=z.read('glm51-'+image+'.json');assert hashlib.sha256(raw).hexdigest()==identity['models']['glm51-'+image]['graph_sha256']
            source=old.read(image+'.json');assert hashlib.sha256(source).hexdigest()==old_receipt['graphs'][image]['sha256']
            tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
            refs=check_inheritance(tree,image)
            graph=compose(json.loads(raw),[json.loads(source)])
            for ref in refs:graph['source_files'][ref['path']]=ref['sha256']
            for path,h in graph['source_files'].items():assert sha(SOURCE/image/path)==h
            for packet in donor['results']:
                if packet['image']!=image:continue
                contract=contracts[packet['internal_name']]
                assert contract['kind']==('sampling' if kind=='sampling' else 'communication')
                review=copy.deepcopy(packet['review'])
                review.update(graph_sha256=digest(graph),implementation=graph['root'])
                review['source_evidence']+=refs
                for proof in review['condition_reviews'].values():proof['evidence']+=refs
                review['condition_reviews']['component_protocol']['reason']+=' The actual GlmMoeDsa subclass inherits the same LM-head interface; PP1 bypasses the Ascend subclass MoE bookkeeping branch.'
                if kind=='collective':
                    review['condition_reviews']['producer_consumer']['reason']+=' Scope is standard TP row-parallel reduction only; sparse attention collectives, EP and fused expert routing are not covered.'
                else:
                    review['condition_reviews']['producer_consumer']['reason']+=' Sampling consumes the inherited full-vocabulary logits independently of the internal sparse attention representation.'
                for boundary in review['boundaries'].values():boundary['evidence']+=refs
                review.setdefault('deployment_requirements',[]).extend(['official GLM-5.1 BF16; no CLI quantization override','PP1; DBO disabled; ordinary TP group; no EP claim','sparse cache recovery separately validated or instance rebuild'])
                results.append(dict(image=image,internal_name=contract['id'],review=review,facts=compile_facts(contract,graph,specs,review),prediction='NOT_FROZEN',qualification_granted=False))
            payload=(json.dumps(graph,sort_keys=True,separators=(',',':'))+'\n').encode()
            payloads[image+'.json']=payload;graphs[image]=dict(sha256=hashlib.sha256(payload).hexdigest())
    stem='glm51-'+kind+'-composed-graphs-v3'
    archive=OUT/(stem+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in payloads.items():z.writestr(name,raw)
    receipt=OUT/(stem+'.json');receipt.write_text(json.dumps(dict(archive_sha256=sha(archive),graphs=graphs),indent=2)+'\n')
    (OUT/('glm51-'+kind+'-semantic-review-v3.json')).write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,metadata_sha256=sha(OUT/'glm51-public-metadata/config.json'),qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(kind=kind,compiled=len(results),frozen=False)))


if __name__=='__main__':
    main('sampling')
    main('collective')
