"""S0-only hardware selection facts from archived files, never import hardware."""
import ast,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parents[1]/'.codex-tmp/p3-static-src-20261210/qwen4'
OUT=ROOT/'docs/v1.1-20261206/entry-audit-20261207/plan-v1.4-proposal-20261211'

def main():
    paths=['vllm_ascend/device/hardware_profile.py','vllm_ascend/device/device_op.py']
    raw={p:(SOURCE/p).read_bytes() for p in paths}
    trees={p:ast.parse(v) for p,v in raw.items()}
    refs={p:dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in raw.items()}
    hp=trees[paths[0]];op=trees[paths[1]]
    selection=[]
    for node in ast.walk(hp):
        if not isinstance(node,ast.Dict):continue
        for key,value in zip(node.keys,node.values):
            if not isinstance(value,ast.Call) or ast.unparse(value.func)!='HardwareProfile':continue
            fields={kw.arg:ast.unparse(kw.value) for kw in value.keywords}
            selection.append(dict(hardware=ast.unparse(key),fields=fields,line=value.lineno,**refs[paths[0]]))
    mapping={}
    for node in ast.walk(op):
        if isinstance(node,ast.Dict):
            for key,value in zip(node.keys,node.values):
                if key is not None and ast.unparse(key).startswith('DeviceAdaptorFamily.'):
                    mapping[ast.unparse(key)]=ast.unparse(value)
    classes={n.name:n for n in op.body if isinstance(n,ast.ClassDef)}
    adapters={}
    for name in set(mapping.values()):
        node=classes[name];methods=[]
        for fun in node.body:
            if not isinstance(fun,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            calls=sorted({ast.unparse(c.func) for c in ast.walk(fun) if isinstance(c,ast.Call)})
            branches=[dict(line=b.lineno,condition=ast.unparse(b.test)) for b in ast.walk(fun) if isinstance(b,ast.If)]
            methods.append(dict(name=fun.name,line=fun.lineno,end_line=fun.end_lineno,calls=calls,branches=branches))
        adapters[name]=dict(bases=[ast.unparse(b) for b in node.bases],methods=methods,**refs[paths[1]] )
    for row in selection:row['adapter']=mapping[row['fields']['device_adaptor_family']]
    result=dict(schema='dcat.platform-source-facts.v1',image_digest='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
        evidence_level='S0',source_refs=refs,hardware=selection,adapters=adapters,
        actual_hardware_branch_confirmed=False,official_driver_compatibility='PENDING_TARGET_IDENTITY',qualification_granted=False)
    (OUT/'platform-source-facts.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(hardware=[(r['hardware'],r['adapter']) for r in selection],methods={n:len(v['methods']) for n,v in adapters.items()})))

if __name__=='__main__':main()
