"""Separate static accelerator dispatch from byte deltas, without importing captured code."""
import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import tarfile

from compare_source_a3 import load

P = Path(__file__).resolve().parents[2] / 'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
A3 = 'v0.30.0.post2-a3-a7ab08f1f7e8-weekend-s0-r1-pc.json'
A5 = 'v0.30.0.post2-a5-a163eeea83b5-s0-r1-pc.json'
DISPATCH = re.compile(r'\bA5\b|ascend_?950|is_a5|is_950|_a5\b|_950\b|DeviceOp.*950|soc_version.*950', re.I)
OP = re.compile(r'\b(?:npu_|aclnn|hccl|torch\.ops\.|triton\.|torch_npu\.)', re.I)


def family(name):
    if name.startswith(('symbols/','cann_', 'torch_npu/')): return 'native'
    if not name.startswith('vllm_ascend/'): return name.split('/')[0]
    if 'sfa' in name or 'dsa' in name or 'indexer' in name: return 'sfa'
    if 'quant' in name or 'moe' in name: return 'quant_moe'
    if 'cache' in name or 'kv_' in name or 'attention' in name: return 'kv_attention'
    if '/device/' in name: return 'platform'
    if '/ops/' in name: return 'operators'
    return 'plugin'


def profile(tree, arch):
    names = {n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign)
             and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    def refs(e):
        if isinstance(e,ast.Name): return refs(names[e.id])
        if isinstance(e,ast.BinOp) and isinstance(e.op,ast.BitOr): return refs(e.left)|refs(e.right)
        if isinstance(e,ast.Call) and ast.unparse(e.func)=='frozenset': return refs(e.args[0])
        assert isinstance(e,ast.Set) and all(isinstance(v,ast.Attribute) and ast.unparse(v.value)=='HardwareCapability' for v in e.elts)
        return {v.attr for v in e.elts}

    node, = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)=='HardwareProfile'
             and any(k.arg=='_device_type' and ast.unparse(k.value)=='AscendDeviceType.'+arch for k in n.keywords)]
    fields = {kw.arg:kw.value for kw in node.keywords}
    caps = refs(fields.pop('capabilities'))
    return dict(line=node.lineno,capabilities=sorted(caps),policies={k:ast.unparse(names[v.id] if isinstance(v,ast.Name) else v) for k,v in fields.items()})


def branch_catalog(doc, files, arch):
    root = Path(json.loads(doc.read_bytes())['pc_directory']) / 'output/capture'
    by_file, uses, hardware = {}, {}, None
    with tarfile.open(root/'sources.tar.gz','r|gz') as t:
        for entry in t:
            path = entry.name
            if not path.startswith('vllm_ascend/') or not path.endswith('.py'): continue
            raw = t.extractfile(entry).read()
            assert sha256(raw).hexdigest() == files[path] and path not in by_file
            src = raw.decode('utf8')
            if not DISPATCH.search(src) and 'HardwareCapability' not in src: continue
            tree = ast.parse(src)
            if path=='vllm_ascend/device/hardware_profile.py':
                hardware=profile(tree,arch)
            else:
                for n in ast.walk(tree):
                    if isinstance(n,ast.Attribute) and ast.unparse(n.value)=='HardwareCapability':
                        uses.setdefault(n.attr,[]).append([path,n.lineno])
            if not DISPATCH.search(src): continue
            lines = src.splitlines()
            refs = {}
            for node in ast.walk(tree):
                if isinstance(node, (ast.Name,ast.Attribute,ast.ClassDef,ast.FunctionDef,ast.Constant,ast.alias)):
                    name = next((getattr(node,k) for k in ('id','attr','name','value') if hasattr(node,k)),None)
                    if not isinstance(name,str) or '\n' in name or not DISPATCH.search(name): continue
                    refs[node.lineno] = lines[node.lineno-1].strip()[:150]
            calls = set()
            for call in ast.walk(tree):
                if isinstance(call,ast.Call):
                    symbol = ast.unparse(call.func)
                    if OP.search(symbol) and len(symbol) <= 110: calls.add(symbol)
            if refs:
                by_file[path] = dict(family=family(path),sha256=files[path],
                                     references=sorted(refs.items()),file_calls=sorted(calls))
    assert hardware
    return by_file,hardware,uses


def main():
    a,x = load(P/A3)
    b,y = load(P/A5)
    assert a['repo_digest']=='sha256:a7ab08f1f7e8c668f7a373789ba5de4476d37f68f95b26724a18b6eff768ce37'
    assert b['repo_digest']=='sha256:a163eeea83b58f0ceb35a7db17680af06941a54fbb4905ea0640ad46322d4226'
    counts, changed = {}, {}
    for path in sorted(x.keys() | y.keys()):
        status = 'a5_only' if path not in x else 'a3_only' if path not in y else 'equal' if x[path]==y[path] else 'different'
        counts.setdefault(family(path),Counter())[status] += 1
        if status!='equal':
            changed[path] = dict(a3=x.get(path),a5=y.get(path))
    a3,h3,u3 = branch_catalog(P/A3,x,'A3')
    a5,h5,u5 = branch_catalog(P/A5,y,'A5')
    c3,c5 = set(h3['capabilities']),set(h5['capabilities'])
    delta = {k:dict(a3=k in c3,a5=k in c5,refs_a3=u3.get(k,[]),refs_a5=u5.get(k,[])) for k in sorted(c3^c5)}
    assert a5 and a3
    common = sorted(k for k in a3.keys() & a5.keys() if x[k]==y[k])
    out = dict(a3=a,a5=b,hardware_a3=h3,hardware_a5=h5,capability_changes=delta,counts=counts,delta=changed,common_dispatch_candidates=common,
               a5_candidates=a5,only_in_a3={k:a3[k] for k in sorted(a3.keys()-a5.keys())},
               caveat='Static references only. File calls include other branches, not execution proof.',
               devices_used=False,qualification_granted=False)
    (P/'post2-a5-vs-a3.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print(counts,len(a3),len(a5),len(common))


if __name__=='__main__': main()
