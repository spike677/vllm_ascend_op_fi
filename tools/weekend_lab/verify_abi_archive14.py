"""Recheck the exact V4.1 A3 artifacts before considering another image transfer."""
from v4_1214 import *
def read(path):return json.loads(path.read_bytes())
m=read(P/'official-v41-forecast-r1.json')
b=read(P/'cann921-s2.json')
s=read(P/'v0.32.0rc1-a3-ceeb43a7cc17-s12-r1.json')
assert b['pc_verified'] and b['image_id']==s['image_id']==m['image']
assert b['archive_sha256']==read(P/'v0.32.0rc1-a3-ceeb43a7cc17-cleanup.json')['pc_archives']['weekend-20261211/cann921-s2-r1.tar.gz']
t=Path(s['pc_directory'])/'results/output/torch_npu.json'
assert sha(t.read_bytes())==s['s1']['torch_npu']['sha256']
v=read(OUT/'abi-v4.json')
result=dict(image=m['image'],digest=m['digest'],basis='target image archived dlopen + nm, no device',
            archive=b['archive_sha256'],receipt_sha=sha((P/'cann921-s2.json').read_bytes()),
            torch_npu=read(t),hccl=b['hccl_version_headers'],cann=b['toolkit'],qualification=False)
for f in ('hccl_quant.cpp','postwrite/postwrite.cpp','postwrite/postwrite.h'):
    assert b['source_files'][f]==v['inputs'][Path(f).name]
for k,file in [('hccl','libb3_hccl_quant.so'),('postwrite','libdcat_postwrite.so')]:
    commands=[r for r in b['commands'] if any(arg.endswith('/'+file) for arg in r['args']) and r['returncode']==0]
    actual=next(r for r in commands if 'ctypes.CDLL' in str(r['args']))
    exported=next(r['stdout'].split() for r in commands if r['args'][0]=='nm')
    resolved=json.loads(next(l for l in actual['stdout'].splitlines() if l.startswith('{"symbols":')))['symbols']
    required=set(v[k]['existing']['symbols'])
    assert required<=set(exported) and required-{'HcclAllReduce'}<=set(resolved)
    assert b['artifacts'][file]==v[k]['existing']['sha256']
    result[k]=dict(selected='existing',sha256=b['artifacts'][file],dlopen_symbols=resolved,
                   nm_only=sorted(required-set(resolved)))
(OUT/'abi-v41.json').write_bytes(pack(result))
