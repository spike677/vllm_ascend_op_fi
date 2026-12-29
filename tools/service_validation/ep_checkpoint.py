"""Read-only CPU reference for contiguous whole-expert shards.

Run beside expert_checkpoint.py on the model host. Return only digests and
geometry. Runtime ownership must independently match the selected EP layout.
"""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import argparse
import json
import numpy as np

if __package__:
    from .expert_checkpoint import Parts, check, expert, scale_words
else:
    from expert_checkpoint import Parts, check, expert, scale_words


def projection(values,gain):
    a=np.concatenate(values).reshape(2,-1)
    maxima=np.max(np.abs(a),axis=1)
    change=np.broadcast_to((maxima*np.float32(gain))[:,None],a.shape)
    check((change>a).all(),'NO_CHANGE')
    return maxima.astype('<f4').tobytes(),scale_words(change).tobytes()


def inspect(root,index_sha,layer,ep,gain):
    check(type(gain) is int and 1<gain<1<<16,'GAIN')
    with ExitStack() as stack:
        parts=Parts(root,stack)
        cfg=parts.document('config.json')['text_config']
        index='quant_model_weights.safetensors.index.json'
        parts.index=parts.document(index)['weight_map']
        check(parts.hashes[index]==index_sha,'INDEX_IDENTITY')
        desc=parts.document('quant_model_description.json')
        h,mid,n,total=(cfg[k] for k in ('hidden_size','moe_intermediate_size','num_experts','num_hidden_layers'))
        check(all(type(x) is int and x>0 for x in (h,mid,n,total,ep))
              and h*mid<=1<<24 and ep<=n<=1024 and n%ep==0 and
              type(layer) is int and 0<=layer<total,'GEOMETRY')
        size=n//ep
        results=[]
        for slot in range(ep):
            peak,target=sha256(),sha256()
            sums={}
            counts={}
            for i in range(slot*size,(slot+1)*size):
                src=[]
                offsets=[]
                for role in ('gate','up','down'):
                    prefix=f'model.language_model.layers.{layer}.mlp.experts.{i}.{role}_proj.'
                    check(desc[prefix+'weight']=='W4A8_DYNAMIC','QUANT_METHOD')
                    width,k,groups=(h,mid,16) if role=='down' else (mid,h,1)
                    src.append((parts.read(prefix+'weight','I8',(width//2,k)),
                                parts.read(prefix+'weight_scale','F32',(width,1)),
                                parts.read(prefix+'scale_bias','F32',(width,groups))))
                    offsets.append(parts.read(prefix+'weight_offset','F32',(width,1)))
                peaks,changed=projection((src[0][1],src[1][1]),gain)
                peak.update(peaks)
                target.update(changed)
                values,=expert(src,h,mid,1)
                values.update(w13_weight_offset=np.concatenate(offsets[:2]),w2_weight_offset=offsets[2])
                for name,value in values.items():
                    sums.setdefault(name,sha256()).update(value.tobytes(order='C'))
                    counts[name]=counts.get(name,0)+value.nbytes
            results.append(dict(first=size*slot,stop=size*(slot+1),peak_sha256=peak.hexdigest(),
                                target_sha256=target.hexdigest(),nbytes=counts,
                                fields={k:v.hexdigest() for k,v in sums.items()}))
        parts.finish()
        return dict(layer=layer,experts=n,ep=ep,source=parts.hashes,slots=results,gain=gain,
                    tp=1,contiguous=True,devices_used=False,actual_reader=False,qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--index-sha',required=True)
    for k in ('layer','ep','gain'):
        p.add_argument('--'+k,type=int,required=True)
    a=p.parse_args()
    print(json.dumps(inspect(a.model,a.index_sha,a.layer,a.ep,a.gain),sort_keys=True))
