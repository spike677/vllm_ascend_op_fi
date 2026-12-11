"""Reuse an identical inherited head chain after proving the real model MRO."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inheritance(tree,image):
    base='vllm.model_executor.models.deepseek_v2.'
    node=tree.node(tree.resolve(base+'GlmMoeDsaForCausalLM'))
    assert [ast.unparse(x) for x in node.bases]==['DeepseekV2ForCausalLM']
    assert len(node.body)==1 and isinstance(node.body[0],ast.Pass),'GLM_DSA_NO_LONGER_IDENTICAL_SUBCLASS'
    refs=[evidence(tree,base+'GlmMoeDsaForCausalLM')]
    if image=='qwen4':
        symbol='vllm_ascend.models.deepseek_mtp.AscendGlmMoeDsaForCausalLM'
        node=tree.node(tree.resolve(symbol));assert [ast.unparse(x) for x in node.bases]==['GlmMoeDsaForCausalLM']
        methods={x.name:x for x in node.body if isinstance(x,ast.FunctionDef)}
        assert set(methods)=={'__init__','load_weights'},'GLM_ASCEND_ADDED_HEAD_OR_FORWARD_OVERRIDE'
        init=methods['__init__'];assert len(init.body)==2
        first=init.body[0];assert isinstance(first,ast.Expr) and isinstance(first.value,ast.Call)
        assert ast.unparse(first.value.func)=='super().__init__'
        branch=init.body[1];assert isinstance(branch,ast.If) and ast.unparse(branch.test)=='vllm_config.parallel_config.pipeline_parallel_size > 1'
        assert len(branch.body)==1 and ast.unparse(branch.body[0])=='self.num_moe_layers = len(self.moe_layers)'
        refs.append(evidence(tree,symbol))
    return refs


def main():
    identity=read(OUT/'a4-corrected-identities-20261212.json');corrected=OUT/identity['archive']['path']
    assert sha(corrected)==identity['archive']['sha256']
    donor=read(OUT/'v2lite-head-semantic-review-v3.json');old_archive=OUT/donor['graph_archive'];old_receipt=read(OUT/donor['graph_receipt'])
    assert sha(old_archive)==old_receipt['archive_sha256']
    config=read(OUT/'glm51-public-metadata/config.json')
    assert config['architectures']==['GlmMoeDsaForCausalLM'] and config['tie_word_embeddings'] is False
    assert config['dtype']=='bfloat16' and not config.get('quantization_config')
    specs=read(OUT.parent/'p3-component-specs-20261210.json')['entries']
    contracts={c['id']:c for c in read(OUT/'boundary-contracts-v3.json')['contracts']}
    results=[];payloads={};graphs={}
    with zipfile.ZipFile(corrected) as z,zipfile.ZipFile(old_archive) as old:
        for image in ('026','qwen4'):
            raw=z.read('glm51-'+image+'.json');assert hashlib.sha256(raw).hexdigest()==identity['models']['glm51-'+image]['graph_sha256']
            original=old.read(image+'.json');assert hashlib.sha256(original).hexdigest()==old_receipt['graphs'][image]['sha256']
            tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files']);refs=check_inheritance(tree,image)
            g=compose(json.loads(raw),[json.loads(original)])
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for path,h in g['source_files'].items():assert sha(SOURCE/image/path)==h
            for p in donor['results']:
                if p['image']!=image:continue
                c=contracts[p['internal_name']];review=copy.deepcopy(p['review'])
                review.update(graph_sha256=digest(g),implementation=g['root'])
                # Only the model identity changes: every inherited head call,
                # gather, sampler and numerical protocol remains the donor graph.
                review['source_evidence']+=refs
                for proof in review['condition_reviews'].values():
                    proof['reason']=proof['reason'].replace('V2-Lite','GLM-5.1 (official BF16, no quantization override)')
                    proof['evidence']+=refs
                review['condition_reviews']['component_protocol']['reason']+=' The empty GlmMoeDsa subclass inherits the complete head; the Ascend subclass changes only PP MoE bookkeeping and weight loading.'
                review['condition_reviews']['unique_boundary']['reason']+=' PP1 excludes the Ascend MoE bookkeeping branch. DSA internals are outside this head contract; they are not granted numeric injection support.'
                for b in review['boundaries'].values():
                    b['evidence']+=refs
                    for m in b['consumer_mapping']:
                        if 'excluded_by' in m:
                            m['excluded_by']['reason']=m['excluded_by']['reason'].replace('V2-Lite','The inherited GLM-5.1')
                review['deployment_requirements']+=['official GLM-5.1 BF16; no CLI quantization override','sparse cache recovery separately validated or instance rebuild']
                results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN',runtime_registry_join='PENDING'))
            payload=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();payloads[image+'.json']=payload
            graphs[image]=dict(sha256=hashlib.sha256(payload).hexdigest(),source_files=len(g['source_files']))
    archive=OUT/'glm51-head-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,raw in payloads.items():z.writestr(name,raw)
    receipt=OUT/'glm51-head-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=sha(archive),graphs=graphs),indent=2)+'\n')
    (OUT/'glm51-head-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,
        metadata_sha256=sha(OUT/'glm51-public-metadata/config.json'),qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),runtime_registry_join='PENDING',frozen=False)))


if __name__=='__main__':main()
