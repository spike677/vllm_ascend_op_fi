"""Compare selected install-time CANN and HCCL entry declarations and symbols with no devices."""
import re
import tarfile
from q4_compare19 import (R,check,pack,read,digest,sha,folder,exports,D)

HEADERS=['cann_headers_1/aclnnop/aclnn_'+k+'.h' for k in (
    'dynamic_quant','quant_matmul_v4','grouped_matmul_v5','fused_infer_attention_score',
    'lightning_indexer','generic_block_sparse_attention','generic_block_sparse_attention_metadata',
    'moe_distribute_dispatch_v2','moe_distribute_combine_v2','rotary_position_embedding','scatter_nd_update',
    'rms_norm','add_rms_norm')]+['cann_headers_1/hccl/hccl.h']
OPTIONAL={'operators':'q4_fused19.py','cann-env':'q4_cann_env19.py','extension':'q4_extension19.py',
          'direct':'q4_direct19.py'}


def read_inputs(zone,attempt='r1'):
    root=folder(zone,attempt)
    meta=read(root/'capture/manifest.json')
    pc=read(root/'pc.json')
    archive=root/'capture/sources.tar.gz'
    check(digest(archive)==meta['archive_sha256']==pc['archive_sha256'],'ARCHIVE')
    source=read(root/'source.json')
    check(source['image']==meta['image_id'],'IDENTITY')
    portable={}
    for key,tool in OPTIONAL.items():
        v=read(R/(key+'-'+zone+'.json'))
        check(v['image']==meta['image_id'] and v['probe_sha256']==digest(D/tool), 'PIN_'+key)
        check(v['devices_used'] is False and not v['operator_called'] and not v['qualification_granted'],'SCOPE')
        portable[key]=v
    h=portable['operators']
    c=portable['cann-env']
    e=portable['extension']
    for name,mod in h['modules'].items():
        if mod['status']=='STATIC_ELF':
            check(mod['sha256']==source['native'][mod['file']]['sha256'],'LIBRARY')
        elif mod['status']=='IMPORTED':
            check(mod['sha256']==meta['files'][name.replace('.','/')+'.py']['sha256'],'MODULE')
    for p,lib in c['libraries'].items():
        check(e['events'][0]['files'][p]==lib['sha256'],'LIBRARY_HASH')
        if p in source['native']:check(source['native'][p]['sha256']==lib['sha256'],'LIBRARY_SOURCE')
    probe=portable['direct']
    ext=probe['events'][0]
    check(source['native'][ext['extension']]['sha256']==ext['sha256'],'EXTENSION_SHA')
    check(not probe['hardware_dispatch_verified'],'DISPATCH')
    data={}
    syms={}
    pattern=re.compile(r'\b(aclnn[A-Z]\w+|HcclAllReduce)\s*\(([^;{}]*?)\)\s*;')
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            name=member.name
            if name in HEADERS:
                blob=tar.extractfile(member).read()
                check(sha(blob)==meta['files'][name]['sha256'],'HEADER_BYTES')
                src=re.sub(r'/\*.*?\*/|//[^\n]*',' ',blob.decode(),flags=re.S)
                params={k:' '.join(a.split()) for k,a in pattern.findall(src)}
                data[name]=dict(sha256=sha(blob),functions={k:dict(params_sha256=sha(s.encode()),args=s.count(',')+1)
                        for k,s in params.items()})
            elif name.startswith('symbols/') and ('libopapi.so.' in name or 'libhccl.so.' in name):
                blob=tar.extractfile(member).read()
                check(sha(blob)==meta['files'][name]['sha256'],'TABLE')
                syms[name]={a[3].split('@')[0] for a in exports(blob)}
    check(len(syms)==2 and len(data)==len(HEADERS),'COVERAGE')
    for hinfo in data.values():
        for k,func in hinfo['functions'].items():
            func['exported_by']=[name for name,symbols in syms.items() if k in symbols]
    return data,portable


def compare():
    a,src_a=read_inputs('a2')
    b,src_b=read_inputs('a3')
    def normalized(p):
        return {group:{k:v for k,v in data.items() if k not in ('image','probe_sha256')}
                for group,data in p.items()}
    changes={n:a[n]==b[n] for n in HEADERS}
    groups={k:normalized(src_a)[k]==normalized(src_b)[k] for k in OPTIONAL}
    def surface(item):
        return dict(operators={mod:v.get('params') for mod,v in item['operators']['modules'].items() if v['status']=='IMPORTED'},
                    schemas=item['operators']['schemas'],fallback=item['cann-env']['gbsa_fallback'])
    def loads(item):
        return {k:dict(loaded=item[k]['loaded'],exit_code=item[k]['exit_code']) for k in ('direct','extension')}
    result=dict(python_surface_equal=surface(src_a)==surface(src_b),
                extension_status=dict(a2=loads(src_a),a3=loads(src_b)),headers_equal=changes,a2=a,a3=b,probes_equal=groups,devices_used=False,
                operator_called=False,qualification_granted=False)
    (R/'signatures.json').write_bytes(pack(result))
    print(sum(changes.values()),len(changes),groups)
    for item in [a,b]:
        print('not parsed',[n for n,v in item.items() if not v['functions']])
        print('not in sampled exports',[name for v in item.values() for name,d in v['functions'].items() if not d['exported_by']])


if __name__=='__main__':compare()
