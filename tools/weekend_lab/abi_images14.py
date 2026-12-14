from v4_1214 import *
import ast
name='dcat-blue-1214-abi-'+sys.argv[1]
b=ROOT/'fault_injection/b3'
symbols={s.targets[0].id:ast.literal_eval(s.value) for s in ast.parse((b/'stack_probe.py').read_text()).body
         if isinstance(s,ast.Assign) and s.targets[0].id.endswith('_SYMBOLS')}
native=ROOT/'fault_injection/native_adapters/postwrite'
spec={'postwrite':['/post.so','d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274','postwrite.cpp',symbols['POSTWRITE_SYMBOLS']],
'hccl':['/hook.so','2d0480efea58bc42fff1fd28b6bd370ef289f35fb37d460c94097d3a9f445bb3','hccl_quant.cpp',symbols['HCCL_SYMBOLS']+('HcclAllReduce',)]}
files={f.name:f.read_bytes() for f in [D/'abi_probe14.py',b/'hccl_quant.cpp',native/'postwrite.cpp',native/'postwrite.h']}
files['spec.json']=pack(spec)
upload(name,files,stage=True)
for model in sys.argv[2:] or ('v4','v41'):
    assert model in ('v4','v41','q4')
    if model=='q4':
        image=json.loads((OUT/'dcat-blue-1214-q4-qfollow-r3-input.json').read_bytes())['image']
        assert image=='sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7'
    else:image=json.loads((P/('official-'+model+'-forecast-r1.json')).read_bytes())['image']
    root='/home/dcat-q38-full-20261201/'
    cmd=['docker','run','--rm','--network','none','-v','/dev/null:/etc/ld.so.preload:ro',
        '-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','-v',root+name+':/work:ro','-w','/work',
        '-v',root+'b2-screenshot-r2-20261205/release/native/libdcat_postwrite.so:/post.so:ro',
        '-v',root+'v11-native030-20261206/build/libb3_hccl_quant.so:/hook.so:ro',
        '--entrypoint','bash',image,'-c','source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true; python -B abi_probe14.py']
    res=remote("import subprocess as sp\nr=sp.run(%r,capture_output=True,text=True,timeout=285)\nprint(r.stdout if not r.returncode else r.stderr[-1000:])"%cmd)
    if 'RESULT=' not in res:raise RuntimeError(res[-1000:])
    data=json.loads(res.split('RESULT=')[-1].splitlines()[0])
    data.update(image=image,inputs=json.loads(files['input.json']))
    (OUT/('abi-'+model+'.json')).write_bytes(pack(data))
    print(model,data['cann'],[(k,data[k]['selected'],data[k].get('build_rc')) for k in spec])
