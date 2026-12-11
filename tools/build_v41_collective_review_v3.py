"""Review the standard V4.1 TP coordinator, without granting DSA or EP."""
import ast
import copy
import hashlib
import json
import zipfile
from build_glm51_head_review_v3 import OUT,read,sha
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL


def main():
    image='qwen4';key='deepseek_v41-'+image
    identity=read(OUT/'a4-corrected-identities-20261212.json')
    source=OUT/identity['archive']['path'];assert sha(source)==identity['archive']['sha256']
    donor=read(OUT/'v2lite-collective-semantic-review-v3.json')
    archive=OUT/donor['graph_archive'];receipt=read(OUT/donor['graph_receipt'])
    assert sha(archive)==receipt['archive_sha256']
    tree=SourceTree(SOURCE/image,read(LOCAL/image/'manifest.json')['files'])
    symbol='vllm_ascend.models.deepseek_v41.model.init_attention_projections'
    node=tree.node(tree.resolve(symbol))
    assignments=[n for n in ast.walk(node) if isinstance(n,ast.Assign) and any(ast.unparse(t)=='self.wo_b' for t in n.targets)]
    assert len(assignments)==1
    call=assignments[0].value;assert isinstance(call,ast.Call) and ast.unparse(call.func)=='RowParallelLinear'
    assert {x.arg:ast.unparse(x.value) for x in call.keywords}['reduce_results']=='reduce_results'
    decoder=tree.node(tree.resolve('vllm_ascend.models.deepseek_v41.model.DeepseekV41DecoderLayer.__init__'))
    assert any(isinstance(n,ast.keyword) and n.arg=='reduce_results' and ast.unparse(n.value)=='not self.use_sequence_parallel_moe' for n in ast.walk(decoder))
    refs=[evidence(tree,symbol),evidence(tree,'vllm_ascend.models.deepseek_v41.model.DeepseekV41DecoderLayer.__init__'),
          evidence(tree,'vllm_ascend.models.deepseek_v41.vl_model.AscendDeepseekV41ForCausalLM')]
    with zipfile.ZipFile(source) as z,zipfile.ZipFile(archive) as old:
        raw=z.read(key+'.json');assert hashlib.sha256(raw).hexdigest()==identity['models'][key]['graph_sha256']
        other=old.read(image+'.json');assert hashlib.sha256(other).hexdigest()==receipt['graphs'][image]['sha256']
        graph=compose(json.loads(raw),[json.loads(other)])
    for ref in refs:graph['source_files'][ref['path']]=ref['sha256']
    for path,h in graph['source_files'].items():assert sha(SOURCE/image/path)==h
    specs=read(OUT.parent/'p3-component-specs-20261210.json')['entries']
    contracts={c['id']:c for c in read(OUT/'boundary-contracts-v3.json')['contracts']}
    results=[]
    for packet in donor['results']:
        if packet['image']!=image:continue
        contract=contracts[packet['internal_name']];assert contract['kind']=='communication'
        review=copy.deepcopy(packet['review']);review.update(graph_sha256=digest(graph),implementation=graph['root'])
        review['source_evidence']+=refs
        for proof in review['condition_reviews'].values():proof['evidence']+=refs
        review['condition_reviews']['producer_consumer']['reason']+=' V4.1 wo_b is RowParallelLinear, with reduction enabled when sequence-parallel MoE is disabled. The claim covers only calls that enter this actual standard TP coordinator, not the opaque DSA operator, EP, HC or fused expert communications.'
        review['deployment_requirements']=['TP2, BF16 eager; no DBO or speculative decoding','PP/DP/PCP/DCP=1; use_sequence_parallel_moe=False','standard NPU TP communicator; quantized_ar and ca_comm disabled','all-worker control membership separately verified','Native variant additionally requires a verified local ABI and real HCCL call evidence']
        for boundary in review['boundaries'].values():boundary['evidence']+=refs
        results.append(dict(image=image,internal_name=contract['id'],review=review,facts=compile_facts(contract,graph,specs,review),prediction='NOT_FROZEN',qualification_granted=False))
    payload=(json.dumps(graph,sort_keys=True,separators=(',',':'))+'\n').encode()
    stem='deepseek_v41-collective-composed-graphs-v3';target=OUT/(stem+'.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr(image+'.json',payload)
    rec=OUT/(stem+'.json');rec.write_text(json.dumps(dict(archive_sha256=sha(target),graphs={image:dict(sha256=hashlib.sha256(payload).hexdigest())}),indent=2)+'\n')
    (OUT/'deepseek_v41-collective-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=target.name,graph_receipt=rec.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
