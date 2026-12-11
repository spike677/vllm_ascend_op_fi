"""V2-Lite artifact-to-registry correspondence and source graph, no inference."""
import hashlib
import json
import zipfile
from pathlib import Path
from framework_analysis.sources import SourceTree
from framework_analysis.graph import graph
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT,RUNNERS


def main():
    metadata=ROOT/'.codex-tmp/v2lite-prediction-20261211'
    cfg=json.loads((metadata/'config.json').read_bytes())
    receipt=json.loads((metadata/'receipt.json').read_bytes())
    assert cfg['architectures']==['DeepseekV2ForCausalLM']
    for name,row in receipt['metadata'].items():
        assert hashlib.sha256((metadata/name).read_bytes()).hexdigest()==row['sha256']
    raws={};records={}
    for image,runner in RUNNERS.items():
        discovery=json.loads((ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image/'discovery.json').read_bytes())
        entry=next(a for a in discovery['architectures'] if a['architecture']==cfg['architectures'][0])
        implementations={c['implementation'] for c in entry['candidates']}
        assert implementations=={'vllm.model_executor.models.deepseek_v2:DeepseekV2ForCausalLM'},implementations
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        root=next(iter(implementations)).replace(':','.')
        model=graph(tree,root,class_budget=128,patches=discovery['patches'])
        from generate_p3_framework_read_rules import IMAGES
        model['image_digest']=IMAGES[image]
        model['architecture']=cfg['architectures'][0]
        runtime=graph(tree,runner,class_budget=128,patches=discovery['patches'])
        runtime['image_digest']=model['image_digest']
        merged=compose(model,[runtime])
        refs=[evidence(tree,root),evidence(tree,root+'.__init__'),evidence(tree,root+'.compute_logits')]
        for candidate in entry['candidates']:
            assert hashlib.sha256((SOURCE/image/candidate['path']).read_bytes()).hexdigest()==candidate['sha256']
        raw=(json.dumps(merged,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw
        records[image]=dict(sha256=hashlib.sha256(raw).hexdigest(),calls=len(merged['calls']),
            classes=len(merged['classes']),source_files=len(merged['source_files']),
            implementation=root,registry_candidates=entry['candidates'],model_evidence=refs,
            unresolved=merged['unresolved'],semantic_joins='PENDING_SOURCE_REVIEW')
    path=OUT/'v2lite-model-runner-graphs-v3.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for image,raw in raws.items():archive.writestr(image+'.json',raw)
    result=dict(status='SOURCE_GRAPH_NOT_PREDICTION',artifact_metadata=receipt,
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),graphs=records,
        graph_does_not_imply_semantic_support=True,qualification_granted=False)
    (OUT/'v2lite-model-runner-graphs-v3.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:{f:v for f,v in row.items() if f in ('calls','classes','source_files','implementation')} for k,row in records.items()}))


if __name__=='__main__':main()
