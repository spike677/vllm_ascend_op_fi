"""Read-only, on-host check of packed expert layouts against saved allocation hashes.

Only load the declared language backbone, never model code. The output contains
digests and counts only. Matching a stored representation cannot prove a call.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import numpy as np


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    data=dict(pairs)
    check(len(pairs)==len(data),'DUPLICATE_FIELD')
    return data


def packed_nz(matrix):
    """Candidate INT8-container NZ order for aligned, transposed ModelSlim weights."""
    k,n=matrix.shape
    check(matrix.dtype==np.int8 and k%16==n%32==0,'PACKING')
    return matrix.reshape(k//16,16,n//32,32).transpose(2,0,1,3).copy(order='C')


def scale_words(values):
    check(values.dtype==np.float32 and np.isfinite(values).all()
          and (values>0).all(),'SCALE_DOMAIN')
    return values.astype('<f4',copy=False).view('<u4').astype('<i8')


def stat_key(p):
    s=p.stat()
    return (s.st_dev,s.st_ino,s.st_mtime_ns,s.st_size)


class Parts:
    def __init__(self,root,stack):
        self.root=root
        self.stack=stack
        self.stamps={}
        self.handles={}
        self.hashes={}

    def path(self,name):
        check(type(name)==str and Path(name).name==name and name not in ('.','..'),'NAME')
        p=self.root/name
        check(not p.is_symlink() and p.is_file(),'SHARD')
        self.stamps[p]=stat_key(p)
        return p

    def document(self,name):
        path=self.path(name)
        check(path.stat().st_size<=256<<20,'DOCUMENT_SIZE')
        raw=path.read_bytes()
        self.hashes[name]=sha256(raw).hexdigest()
        return json.loads(raw,object_pairs_hook=unique)

    def read(self,field,kind,shape):
        file=self.index[field]
        check(re.fullmatch(r'quant_model_weights-\d{5}-of-\d{5}\.safetensors',file),'SHARD_NAME')
        if file not in self.handles:
            p=self.path(file)
            f=self.stack.enter_context(p.open('rb'))
            n,=struct.unpack('<Q',f.read(8))
            check(0<n<=64<<20,'HEADER')
            raw=f.read(n)
            self.hashes[file+':header']=sha256(raw).hexdigest()
            self.handles[file]=(f,n+8,json.loads(raw,object_pairs_hook=unique),p.stat().st_size)
        f,base,items,size=self.handles[file]
        desc=items[field]
        start,end=desc['data_offsets']
        dtype={'I8':'i1','F32':'<f4'}[kind]
        check(desc['shape']==list(shape) and desc['dtype']==kind and
              type(start) is type(end) is int and 0<=start<end<=size-base and
              end-start==int(np.prod(shape))*np.dtype(dtype).itemsize,'SHAPE')
        f.seek(base+start)
        return np.frombuffer(f.read(end-start),dtype=dtype).reshape(shape)

    def finish(self):
        check(all(stat_key(k)==v for k,v in self.stamps.items()),'SHARD_CHANGED')


def expert(source,hidden,mid,parallel):
    """Return both physical projections for each TP shard, in local expert order."""
    check(0<parallel and mid%(2*parallel)==0 and 16%parallel==0,'SHARD_ALIGNMENT')
    gate,up,down=source
    local=mid//parallel
    for rank in range(parallel):
        rows=slice(rank*local,(rank+1)*local)
        packed=slice(rows.start//2,rows.stop//2)
        groups=slice(rank*16//parallel,(rank+1)*16//parallel)
        w13=np.concatenate([gate[0][packed],up[0][packed]]).T
        w2=down[0][:,rows].T
        check(w13.shape==(hidden,local) and w2.shape==(local,hidden//2),'SHARD_LAYOUT')
        yield dict(w13_weight=packed_nz(w13),w2_weight=packed_nz(w2),
                   w13_weight_scale=scale_words(np.concatenate([gate[1][rows],up[1][rows]])),
                   w2_weight_scale=scale_words(down[1]),
                   w13_scale_bias=np.concatenate([gate[2][rows],up[2][rows]]).astype('<f4'),
                   w2_scale_bias=np.ascontiguousarray(down[2][:,groups].T).sum(axis=0,dtype='<f4'))


def inspect(root,layers,parallel,index_sha,*,scale_gain=None):
    if scale_gain is not None:
        check(type(scale_gain) in (int,float) and 1<scale_gain<np.inf,'GAIN')
    with ExitStack() as stack:
        parts=Parts(root,stack)
        config=parts.document('config.json')['text_config']
        index='quant_model_weights.safetensors.index.json'
        parts.index=parts.document(index)['weight_map']
        check(parts.hashes[index]==index_sha,'INDEX_IDENTITY')
        desc=parts.document('quant_model_description.json')
        h,mid,n,total=(config[k] for k in ('hidden_size','moe_intermediate_size','num_experts','num_hidden_layers'))
        check(all(type(x) is int and x>0 for x in (h,mid,n,total,parallel))
              and h*mid<=1<<24 and 0<n<=1024 and layers and len(set(layers))==len(layers)
              and all(type(x) is int and 0<=x<total for x in layers),'GEOMETRY')
        out=[]
        for layer in layers:
            whole=[{} for _ in range(parallel)]
            target=sha256()
            local_peaks=[sha256() for _ in whole]
            different=0
            for i in range(n):
                source=[]
                for role in ('gate','up','down'):
                    prefix=f'model.language_model.layers.{layer}.mlp.experts.{i}.{role}_proj.'
                    check(desc[prefix+'weight']=='W4A8_DYNAMIC','QUANT_METHOD')
                    width,k,groups=(h,mid,16) if role=='down' else (mid,h,1)
                    source.append((parts.read(prefix+'weight','I8',(width//2,k)),
                                   parts.read(prefix+'weight_scale','F32',(width,1)),
                                   parts.read(prefix+'scale_bias','F32',(width,groups))))
                if scale_gain is not None:
                    # Independent reference from unsharded gate and up tensors.
                    for _,scale,_ in source[:2]:
                        maximum=scale.max()
                        different+=int(np.any(scale.reshape(parallel,-1).max(axis=1)!=maximum))
                        for r,part in enumerate(scale.reshape(parallel,-1)):
                            local_peaks[r].update(part.max().astype('<f4').tobytes())
                        changed=np.full(mid//parallel,maximum*np.float32(scale_gain),dtype='<f4')
                        check(changed.min()>maximum,'NO_CHANGE')
                        target.update(scale_words(changed).tobytes())
                for rank,values in enumerate(expert(source,h,mid,parallel)):
                    for label,value in values.items():
                        digest=whole[rank].setdefault(label,sha256())
                        digest.update(value.tobytes(order='C'))
            out.append(dict(layer=layer,experts=n,ranks=[
                {k:v.hexdigest() for k,v in local.items()} for local in whole]))
            if scale_gain is not None:
                out[-1]['w13']=dict(gain=scale_gain,domains=n*2,unequal_peaks=different,
                                    peak_digests=[h.hexdigest() for h in local_peaks],
                                    target_sha256=target.hexdigest())
        parts.finish()
        return dict(layers=out,source=parts.hashes,tp=parallel,
                    reconstruction='modelslim_packed_nz_16x32',actual_reader=False,
                    devices_used=False,qualification_granted=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('directory',type=Path)
    cli.add_argument('--layers',type=int,nargs='+',required=True)
    cli.add_argument('--tp',type=int,required=True)
    cli.add_argument('--index-sha',required=True)
    cli.add_argument('--scale-gain',type=float)
    a=cli.parse_args()
    print(json.dumps(inspect(a.directory,a.layers,a.tp,a.index_sha,scale_gain=a.scale_gain),sort_keys=True))
