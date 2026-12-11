"""Predict candidates from a generated graph and exact component declarations."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from framework_analysis.support import predict


def main(graph_path,catalogue_path,registry_path,output):
    paths=[Path(p) for p in (graph_path,catalogue_path,registry_path)]
    graph,catalogue=[json.loads(p.read_bytes()) for p in paths[:2]]
    module=ast.parse(paths[2].read_bytes())
    node=next(n for n in module.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REGISTRY' for t in n.targets))
    registry=ast.literal_eval(node.value)
    result=predict(graph,catalogue,registry,graph['image_digest'])
    result['inputs']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result['counts']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--graph',required=True);p.add_argument('--catalogue',required=True)
    p.add_argument('--registry',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();main(a.graph,a.catalogue,a.registry,a.output)
