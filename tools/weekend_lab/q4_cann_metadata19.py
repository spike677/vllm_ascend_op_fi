"""Compare hardware-specific packaged CANN operator definitions, without executing operators."""
import json
import re
import tarfile

from q4_compare19 import R, check, folder, pack, pairs, read, sha

KIND=('legacy','math','nn','transformer')
INTEREST=re.compile(r'quant|matmul|lightning|rotary|rope|flash|blocksparse|rmsnorm|moe|cache|scatternd|conv3d|topk|silu|swiglu|gateddelta|hccl|gather|allreduce',re.I)


def load(zone,device):
    base=folder(zone,'r1')/'capture'
    expected=read(base/'manifest.json')['files']
    files={f'cann_operator_metadata_0/{device}/aic-{device}-ops-info-{k}.json':k for k in KIND}
    groups={}
    with tarfile.open(base/'sources.tar.gz','r|gz') as t:
        for f in t:
            if f.name not in files:continue
            raw=t.extractfile(f).read()
            check(sha(raw)==expected[f.name]['sha256'],'CANN_METADATA')
            groups[files[f.name]]=json.loads(raw)
    check(set(groups)==set(KIND),'CANN_GROUPS')
    return groups


def compare():
    left=load('a2','ascend910b')
    right=load('a3','ascend910_93')
    records={}
    for k,a in left.items():
        b=right[k]
        rec=records[k]=pairs(a,b)
        rec['review']={}
        for name in sorted(set(a)|set(b)):
            if not INTEREST.search(name) or a.get(name)==b.get(name):continue
            x,y=a.get(name,{}),b.get(name,{})
            rec['review'][name]=dict(a2=sha(pack(x)) if name in a else None,
                    a3=sha(pack(y)) if name in b else None,
                    changed_attributes=sorted(t for t in x.keys()|y.keys() if x.get(t)!=y.get(t)))
        print(k,rec['same'],len(a),len(b),list(rec['review'])[:18])
    output=dict(groups=records,compared=['ascend910b','ascend910_93'],
                runtime_dispatch_verified=False,devices_used=False,qualification_granted=False)
    (R/'cann-metadata.json').write_bytes(pack(output))


if __name__=='__main__':compare()
