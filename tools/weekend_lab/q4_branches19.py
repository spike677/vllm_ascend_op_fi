"""Attribute A2/A3 source differences to individual functions and the released file checks."""
import ast
import re
import zipfile
import tarfile
from pathlib import PurePosixPath

from q4_compare19 import Q, A, HARD, CAP, QSA, R, read, check, pack, sha, folder, KIT, pairs

STATE=Q+'model_state.py'
CUSTOM=A+'_cann_ops_custom/vendors/custom_transformer/'
CUSTOM_HEADER=CUSTOM+'op_api/include/aclnnop/aclnn_ops_transformer_custom.h'
FILES={STATE,QSA,CUSTOM_HEADER,Q+'gbsa.py',Q+'lightning_indexer.py',A+'ops/gbsa.py',CAP,
       A+'ops/triton/qwen4_exp/gate.py',A+'ops/triton/qwen4_exp/qsa.py',
       A+'ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py',
       Q+'qsa_projection_quant.py',HARD,A+'_build_info.py'}

def functions(src):
    result={}
    tree=ast.parse(src)
    for cls in [tree,*tree.body]:
        if not isinstance(cls,(ast.ClassDef,ast.Module)):continue
        for item in cls.body:
            if not isinstance(item,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            name=getattr(cls,'name','module')+'.'+item.name
            result[name]=dict(start=item.lineno,end=item.end_lineno,ast_sha256=sha(ast.dump(item).encode()))
    return result

def material(zone):
    folder_path=folder(zone,'r1')/'capture'
    m=read(folder_path/'manifest.json')
    docs={}
    with tarfile.open(folder_path/'sources.tar.gz','r|gz') as tar:
        for f in tar:
            if f.name not in FILES:continue
            data=tar.extractfile(f).read()
            check(sha(data)==m['files'][f.name]['sha256'],'SOURCE_FILE')
            docs[f.name]=data.decode('utf-8-sig')
    check(set(docs)==FILES,'INVENTORY '+str(FILES-set(docs)))
    return m['files'],docs

def includes(src):
    return sorted(set(re.findall(r'^\s*#include\s+"([^"]+)"',src,re.M)))

def compare():
    a,sa=material('a2')
    b,sb=material('a3')
    functions_delta={}
    for n in FILES:
        if not n.endswith('.py'):continue
        left,right=functions(sa[n]),functions(sb[n])
        changed={key:dict(a2=left.get(key),a3=right.get(key))
                 for key in set(left)|set(right) if left.get(key,{}).get('ast_sha256')!=right.get(key,{}).get('ast_sha256')}
        if changed:functions_delta[n]=changed
    def summarize(s):
        groups={}
        for path in s:
            if path.startswith(CUSTOM+'op_impl/') and '/kernel/' in path:
                parts=PurePosixPath(path).parts
                i=parts.index('kernel')
                device=parts[i+1]
                op=parts[i+2] if len(parts)>i+3 else '<metadata>'
                g=groups.setdefault(device,dict(files=0,ops={}))
                g['ops'][op]=g['ops'].get(op,0)+1
                g['files']+=1
        return groups
    with zipfile.ZipFile(KIT) as z:
        import json
        plan=json.loads(z.read('manifest18.json'))
    offsets={i:sorted(k for k,h in item['files'].items() if b.get(k,{}).get('sha256')!=h) for i,item in plan.items()}
    def subset(files):return {k:r['sha256'] for k,r in files.items() if k.startswith(A) and k.endswith('.py')}
    result=dict(python=pairs(subset(a),subset(b)),function_changes=functions_delta,
         operator_manifests=dict(a2=summarize(a),a3=summarize(b)),
         custom_header_includes=pairs(dict.fromkeys(includes(sa[CUSTOM_HEADER])),dict.fromkeys(includes(sb[CUSTOM_HEADER]))),
         kit_file_drift=offsets, devices_used=False,qualification_granted=False)
    check(len(offsets)==28,'ZIP_ROWS')
    (R/'dispatch-diff.json').write_bytes(pack(result))
    print(result['python'],{k:list(v) for k,v in functions_delta.items()})
    print(result['custom_header_includes'])
    print([k for k,v in offsets.items() if v])

if __name__=='__main__':compare()
