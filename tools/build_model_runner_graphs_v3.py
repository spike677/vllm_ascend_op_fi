"""Join archived GLM model graphs with independently parsed actual runner code."""
import hashlib
import json
from pathlib import Path
import zipfile
from framework_analysis.sources import SourceTree
from framework_analysis.graph import graph
from framework_analysis.graph_composition import compose
from prepare_p3_static_sources import SOURCE,LOCAL

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
RUNNERS={'026':'vllm_ascend.worker.model_runner_v1.NPUModelRunner',
         'qwen4':'vllm_ascend.worker.v2.model_runner.NPUModelRunner'}


def main():
    result={};records={}
    for image,runner in RUNNERS.items():
        base=ROOT/'.codex-tmp/weekend-glm-graphs-r2'/image
        model=json.loads((base/'graphs/e6b10a0f5329bdeb3eb8.json').read_bytes())
        patches=json.loads((base/'discovery.json').read_bytes())['patches']
        tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
        refreshed=graph(tree,model['root'],class_budget=96,patches=patches)
        refreshed['image_digest']=model['image_digest']
        model=refreshed
        runtime=graph(tree,runner,class_budget=96,patches=patches)
        runtime['image_digest']=model['image_digest']
        backend=graph(tree,'vllm_ascend.attention.attention_v1.AscendAttentionBackendImpl',class_budget=96,patches=patches)
        backend['image_digest']=model['image_digest']
        merged=compose(model,[runtime,backend])
        if image=='qwen4':
            # The actual Worker constructs Ascend's subclass, whose sample
            # override must not disappear behind the upstream base graph.
            from framework_analysis.profile_review import evidence
            factory=evidence(tree,'vllm_ascend.worker.worker.NPUWorker._make_model_runner')
            merged['source_files'][factory['path']]=factory['sha256']
            merged['runner_factory_evidence']=factory
        raw=(json.dumps(merged,sort_keys=True,separators=(',',':'))+'\n').encode()
        result[image]=raw
        records[image]=dict(sha256=hashlib.sha256(raw).hexdigest(),calls=len(merged['calls']),
            classes=len(merged['classes']),lexical_edges=len(merged['data_flow']),
            source_files=len(merged['source_files']),runner=runner,
            graph_gaps=merged['unresolved'],cross_component_edges='not inferred')
    path=OUT/'glm-runner-composed-graphs-v3.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for image,raw in result.items():archive.writestr(image+'.json',raw)
    (OUT/'glm-runner-composed-graphs-v3.json').write_text(json.dumps(dict(
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),graphs=records,
        runtime_join_required=True,qualification_granted=False),indent=2)+'\n')
    print(json.dumps({k:{n:v for n,v in r.items() if n!='graph_gaps'} for k,r in records.items()}))


if __name__=='__main__':main()
