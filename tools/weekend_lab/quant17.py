"""Prepare only 6 explicitly selected Ascend dummy deployments. No downloaded Python."""
import json,re,sys,urllib.request
from collections import Counter
from v4_1214 import ROOT,OUT,pack,sha
MS=ROOT/'.codex-tmp/ds14/ms'
LOCK=json.loads((OUT/'quant17-lock.json').read_bytes())
ROLES={'glm53':'DSA','glm52':'DSA','k3':'KDA','k31':'KDA','m3':'MSA','m31':'MSA'}
def read(key,download=False):
    item=LOCK[key]
    root=MS/item['model']
    result={}
    for name,expected in item['files'].items():
        assert name in ('config.json','quant_model_description.json') and len(expected)==64
        f=root/name
        if download and not f.exists():
            root.mkdir(exist_ok=True,parents=True)
            with urllib.request.urlopen("https://www.modelscope.cn/models/"+item['model']+"/resolve/master/"+name,timeout=120) as r:
                data=r.read(100000001)
            assert sha(data)==expected,name
            with f.open('xb') as out:out.write(data)
        b=f.read_bytes()
        assert sha(b)==expected,(key,name,'ARTIFACT_CHANGED')
        result[name]=json.loads(b)
    return result['config.json'],result['quant_model_description.json']

def project(key,download=False):
    c,q=read(key,download)
    t=c.get('text_config',c)
    role=ROLES[key]
    n=t['num_hidden_layers']
    ids=[0,1,2,3]
    if role=='DSA':
        # dense full index, sparse reuse of that index, sparse fresh index
        ids=[0,3,6]
        assert [t['indexer_types'][i] for i in ids]==['full','shared','full']
        assert [t['mlp_layer_types'][i] for i in ids]==['dense','sparse','sparse']
        t['first_k_dense_replace']=1
        experts=t['n_routed_experts']
    elif role=='KDA':
        # Kimi layer indices here are one based.
        ids=[0,1,3]
        l=t['linear_attn_config']
        assert set(l['kda_layers']).isdisjoint(l['full_attn_layers'])
        assert sorted(l['kda_layers']+l['full_attn_layers'])==list(range(1,n+1))
        for k in ('kda_layers','full_attn_layers'):
            l[k]=[j+1 for j,i in enumerate(ids) if i+1 in l[k]]
        assert l['kda_layers']==[1,2] and l['full_attn_layers']==[3]
        assert t['first_k_dense_replace']==1
        experts=t['num_experts']
        if key=='k31':
            d=t['dsa_config']
            assert set(d['dsa_layers'])==set(range(4,n,4))|{n}
            d['dsa_layers']=[j+1 for j,i in enumerate(ids) if i+1 in d['dsa_layers']]
            assert d['dsa_layers']==l['full_attn_layers']
            assert d['index_topk']==2048 and d['index_head_dim']==128
    else:
        experts=t['num_local_experts']
        s=t['sparse_attention_config']
        assert all(len(s[k])==n for k in ('sparse_attention_freq','sparse_disable_index_value'))
        signatures=list(zip(t['moe_layer_freq'],s['sparse_attention_freq'],s['sparse_disable_index_value']))
        signatures=[v+(q.get(f'language_model.model.layers.{i}.block_sparse_moe.experts.0.w1.weight'),)
                    for i,v in enumerate(signatures)]
        ids=list(dict.fromkeys(signatures.index(v) for v in signatures))
        assert len(ids)>=2 and len(ids)<=5
    for obj in [t,t.get('sparse_attention_config',{})]:
        for field,v in list(obj.items()):
            if isinstance(v,list) and len(v)==n:
                assert field in ('indexer_types','mlp_layer_types','moe_layer_freq','sparse_attention_freq','sparse_disable_index_value'),field
                obj[field]=[v[i] for i in ids]
    t.update(num_hidden_layers=len(ids),num_nextn_predict_layers=0)
    lookup={old:j for j,old in enumerate(ids)}
    out={}
    counts=[Counter() for _ in ids]
    tags=[Counter() for _ in ids]
    for k,v in q.items():
        if k=='optional' or k.startswith('mtp.'):continue
        m=re.match(r'((?:language_model\.)?model\.layers\.)(\d+)(\..+)',k)
        if m:
            if int(m[2]) not in lookup:continue
            j=lookup[int(m[2])]
            k=m[1]+str(j)+m[3]
            if k.endswith('.weight'):
                tags[j][v]+=1
                x=re.search(r'\.experts\.(\d+)\.',k)
                if x:counts[j][int(x[1])]+=1
        assert k not in out
        out[k]=v
    kinds=[]
    for j,i in enumerate(ids):
        moe=bool(t['moe_layer_freq'][j]) if role=='MSA' else j>=t['first_k_dense_replace']
        if moe:assert counts[j]==Counter({e:3 for e in range(experts)}),(key,i,len(counts[j]),experts)
        else:assert not counts[j]
        assert any(k.startswith(('W8A8','W4A8')) for k in tags[j])
        attn=(t['indexer_types'][j] if role=='DSA' else
              ('KDA' if j+1 in l['kda_layers'] else 'DSA' if key=='k31' else 'MLA') if role=='KDA' else
              'MSA' if s['sparse_attention_freq'][j] else 'dense')
        if role=='KDA':
            idx=f'language_model.model.layers.{j}.self_attn.indexer.wq_b.weight'
            assert (attn=='DSA')==(idx in out)
        kinds.append(dict(original=i,attention=attn,moe=moe,experts=len(counts[j]),weights=dict(tags[j])))
    files={'config.json':pack(c),'quant_model_description.json':pack(out)}
    evidence=dict(source=LOCK[key],architecture=c['architectures'][0],family=role,original_depth=n,layers=kinds,
        projected_sha256={k:sha(b) for k,b in files.items()},excluded=['vision','draft','weights','TP8','optional rotation files','original inter-layer distances'],qualification_granted=False)
    return files,evidence

if __name__=='__main__':
    for key in [arg for arg in sys.argv[1:] if not arg.startswith('--')] or LOCK:
        _,p=project(key,'--download' in sys.argv)
        print(key,p['architecture'],p['layers'])
        (OUT/('family-'+key+'-projection.json')).write_bytes(pack(p))
