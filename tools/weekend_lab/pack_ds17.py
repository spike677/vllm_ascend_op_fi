"""Compose an independent V4.1 validation directory without modifying either prior kit."""
from v4_1214 import OUT,ROOT,D,sha,pack,json,sys
from qvision_1214 import replace
from pathlib import Path
import subprocess,zipfile,io

VARIANTS={13:'ds.row13.router_quant_noise',14:'ds41.swa.rotary_tail',20:'ds41.indexer.previous_input',
          37:'ds41.indexer.fixed_scale_floor',40:'ds41.swa.private_slot_swap',41:'ds41.swa.last_column'}
def source(where):
    result={}
    for line in (where/'SHA256SUMS').read_text().splitlines():
        h,n=line.split()
        b=(where/n).read_bytes()
        assert sha(b)==h,n
        result[n]=b
    return result

def prepare():
    base=source(OUT/'yellow-kit')
    extra=source(OUT/'increment')
    original=json.loads(extra['v41.json'])
    cases=original['cases']
    assert len(cases)==15
    sample=next(c for c in cases if c['row']==37)
    original['cases']=[c for c in cases if c['row']!=37]
    for i,v in VARIANTS.items():
        original['cases'].append(dict(sample,row=i,variant=v,adapter='extra',rule=dict(component=v,kind='field'),select='only'))
    extra['v41.json']=pack(original)
    for f in ('extra17.py','ds_cache17.py','routing_probe.py','qround17.py'):extra[f]=(D/f).read_bytes()
    worker=extra['increment_worker.py'].decode()
    worker=replace(worker,'        if self.kind==\'step\':',"""        if self.kind=='extra':
            from extra17 import extra
            return extra(self,op)
        if self.kind=='step':""")
    worker=replace(worker,'                target=resolve(case,discover(runner))',"""                if case['adapter']=='extra':
                    from extra17 import discover_extra
                    target=discover_extra(runner,case)
                else:target=resolve(case,discover(runner))""")
    extra['increment_worker.py']=worker.encode()
    extra['rules17.py']+=b"""
        if case['adapter']=='extra':
            require(r['mode']==case['row'] and r['reads']==r['calls']==1 and not r.get('gap'),'EXTRA_PATH')
            if r['mode']==13:
                require(r['ids'] and r['weights'] and not r['hash_routing'] and r['producer']==r['selected_input'],'ROUTER')
            else:
                require(r['preserved'] and r['before']!=r['used'] and r['output'],'READBACK')
                if r['mode']==20:require(r['last']==r['source'],'DONOR')
                elif r['mode']==37:require(r['used']==r['expected'] and r['scale_before']==r['scale_after'] and r['changed']==r['lowered'],'SCALE')
                else:require(r['used']==r['oracle'] and r['scatter_calls']==r['mla_calls']==1 and r['page']>0,'PAGE')
"""
    tests=extra['test_increment.py'].decode()
    tests=replace(tests,'        conn.send(out)',"""            if c['adapter']=='extra':
                out['counts'].update(mode=c['row'],calls=1,preserved=True,before='a',used='b',oracle='b',output='x',
                    scatter_calls=1,mla_calls=1,page=1,last='donor',source='donor',expected='b',lowered=1,
                    scale_before='s',scale_after='s',ids='i',weights='w',hash_routing=False,producer='p',selected_input='p')
        conn.send(out)""")
    extra['test_increment.py']=tests.encode()
    extra['README.md']=('''# V4.1 现场复测候选

仅使用下文的 v41 命令。保留基础安装、身份核对、排空、核查、回传与失败隔离步骤。标识为 extra 的 6 项单独按行运行。13 检查非哈希路由，14、40 和 41 使用私有 SWA 输入页。第 41 行只记录联合 KV 末列。20 检查真实索引投影的供体行，37 使用原始尺度和向下舍入，该行替代旧包的复合干预。第 10、23 行只表示效果代理。原始 41 行的蓝区核对表见 rows.json。现场若模块、槽布局、设备或调度路径不同，停止该项，保留首次错误。

''' .encode()+extra['README.md'])
    # Later development coverage must not change the already tested ZIP.
    frozen=(OUT/'field-candidates/v41-rows.json').read_bytes()
    assert sha(frozen)=='e68e47f3ae462b7c0dcae7040e041b233233d41ce9636cdc02c7fa1c6419c484'
    rows=json.loads(frozen)
    assert [x['row'] for x in rows]==list(range(1,42))
    field={r['row']:r['variant'] for r in rows if r['variant']}
    assert len(original['cases'])==len(field)==20
    assert field=={r['row']:r['variant'] for r in original['cases']}
    extra['rows.json']=frozen
    for folder in [base,extra]:
        for k,v in folder.items():
            if k.endswith('.py'):compile(v,k,'exec')
        folder['SHA256SUMS']=''.join(sha(folder[k])+'  '+k+'\n' for k in sorted(folder)).encode()
    return base,extra

def build():
    base,extra=prepare()
    files={k+'/'+n:b for k,p in [('yellow-kit',base),('increment',extra)] for n,b in p.items()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for k in sorted(files):z.writestr(zipfile.ZipInfo(k),files[k],compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()
if __name__=='__main__':
    data=build()
    dst=ROOT/'.codex-tmp'/('v41-field-dev-'+sha(data)[:12])
    with zipfile.ZipFile(io.BytesIO(data)) as z:z.extractall(dst)
    print(dst.name,sha(data),flush=True)
    dst.with_suffix('.zip').write_bytes(data)
    subprocess.run([sys.executable,'-B',str(dst/'increment/test_increment.py')],check=True,stdout=subprocess.DEVNULL)
