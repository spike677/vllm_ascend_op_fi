"""Only verified reads in the private V4.1 micro path count. Never grant real-weight qualification."""
from v4_1214 import BASE,OUT,sha,pack,json,sys
from axes17 import axes

def verify(w,mode,live):
    assert w['restored'] and not w.get('error') and not w.get('gap')
    assert w['writes']==int(live) and w['calls']==w['reads']==1 and w['preserved']
    assert (w['changed']>0)==live and (w['used']!=w['before'])==live
    assert w['output'] and len(w['output'])==64
    if mode in (20,37):
        assert w['consumers']==['npu_quant_matmul']
        if mode==37:
            assert w['scale_before']==w['scale_after'] and w['lowered']>0
            if live:assert w['changed']==w['lowered'] and w['expected']==w['used']
        elif live:assert w['last']==w['source']
    else:
        assert mode in (14,40,41) and w['consumers']==['npu_sparse_flash_mla']
        assert w['scatter_calls']==w['mla_calls']==1 and w['shape'][2:]==[1,512]
        assert w['page']>=0 and w['logical']==[0,63] and w['oracle']!=w['before']
        assert w['used']==(w['oracle'] if live else w['before'])
        assert 0<w['bytes']<=512*1024*1024

def verify_rope(w,control,mode,live):
    assert w['restored'] and w['bytes_check']==[] and not w.get('gap')
    assert w['calls']==w['reads']==w['scatter']==w['mla']==1
    assert w['alias'] and w['mutated']>0 and w['scattered']==w['seen']
    assert w['rotated']!=w['original'] and len(w['output'])==64
    assert w['consumers']==['scatter_cache_sk -> npu_sparse_flash_mla']
    assert w['writes']==int(live) and (w['changed']>0)==live
    assert w['original']==control['original'] and w['input_tail']==control['input_tail']
    assert w['detached']==(live and mode==15)
    if mode==15:
        assert w['n']==64 and w['rotated']==control['rotated']
        assert w['seen']==(w['original'] if live else w['rotated'])
        if live:assert w['tail']!=control['tail'] and w['changed']==w['mutated']
    else:
        assert mode==6 and w['n']==4098 and w['prefix'] and w['seen']==w['rotated']
        assert w['table']==control['table'] and len(set(w['table']))==5
        assert w['used']==[w['table'][k] for k in ([2,0,1] if live else [2,3,4])]
        assert w['prefix_rotated']==control['prefix_rotated']
        if live:
            assert all(a!=b for a,b in zip(w['tail_rotated'],control['tail_rotated']))
            assert w['tail']!=control['tail']

def review(rev):
    name='dcat-blue-1214-v41-'+rev
    p=BASE/name
    def read(k):return json.loads((p/(k+'.json')).read_bytes())
    sums=read('SHA256SUMS')
    assert all(sha((p/f).read_bytes())==h for f,h in sums.items())
    frozen=json.loads((OUT/(name+'-input.json')).read_bytes())
    assert all(sums[f]==h for f,h in frozen['files'].items())
    state=read('state')
    assert state['closed']
    evidence=dict(window=name,state=state,manifest_sha256=sha((p/'SHA256SUMS.json').read_bytes()),
                  rows={},observations={},qualification_granted=False,dummy=True)
    modes={37:'同尺度改向下舍入，不等同于历史负数截零',14:'旋转后 SWA 联合 KV 末 64 维量化',40:'私有页内交换 62 和 63 槽',41:'私有 SWA 联合 KV 末列清零',
           20:'索引投影实际 QMM 输入末行替换为前一行'}
    rotary=rev.startswith('dsrope-')
    if rotary:
        modes={15:'联合 KV 旋转写入独立副本，原别名未更新，散写与 MLA 使用旧值',6:'4095 位置保留，4096 和 4097 改读 cos/sin 第 0 和 1 行'}
    pids={}
    ids=set()
    for mode,description in modes.items():
        prefix=str(mode)+'-'
        if prefix+'initial-audit.json' not in sums:continue
        def ranks(k):
            rows=sorted(read(prefix+k),key=lambda w:w['rank'])
            assert [w['rank'] for w in rows]==[0,1]
            for w in rows:
                assert w['tp']==w['ep']==[0,1] and not w.get('error')
                assert pids.setdefault(w['rank'],w['pid'])==w['pid']
            assert len(set(pids.values()))==2
            return rows
        def token(k):
            r=read(prefix+k)
            assert r['id'] and r['id'] not in ids
            ids.add(r['id'])
            assert r['usage']['prompt_tokens']==(4098 if mode==6 else 64) and r['usage']['completion_tokens']==1
            t,=r['choices'][0]['token_ids']
            return t
        obs=evidence['observations'][mode]={}
        if prefix+'failure.json' in sums:obs['refusal']=read(prefix+'failure')
        if prefix+'observe-close.json' in sums:obs['control']=read(prefix+'observe-close')
        if prefix+'inject-result.json' not in sums or not read(prefix+'inject-result')['ok']:continue
        assert all(w['idle'] for w in ranks('initial-audit'))
        base=token('base')
        assert base==token('repeat')==token('observe')
        fault=token('inject')
        for phase in ['observe','inject']:
            assert all(w['idle'] for w in ranks(phase+'-audit'))
            assert base==token(phase+'-after')
            end=ranks(phase+'-close')
            if phase=='inject':obs['live']=end
            for w,a in zip(end,ranks(phase+'-'+phase)):
                assert w['site']==a['site'] and w['owner']==a['owner']==name+'-'+prefix+phase
                assert w['mode']==mode and w['phase']==phase
                if rotary:verify_rope(w,sorted(obs['control'],key=lambda a:a['rank'])[w['rank']],mode,phase=='inject')
                else:verify(w,mode,phase=='inject')
        site,={w['site'] for w in obs['control']+obs['live']}
        obs.update(base=base,fault=fault,after=base)
        evidence['rows'][mode]=dict(site=site,method=description,description='双 rank 旋转、实际散写与 MLA 读取通过' if rotary else '双 rank 私有输入实测，原缓冲未变',
            gap='历史 K/V 末列与输入替换的对应关系待核' if mode==41 else '真实部署尚待验证',
            axes=axes('双 rank 写入、消费通过',description,'小样首 token '+('变化' if base!=fault else '未变化'),
                      ('请求内临时计算，解除和空闲审计通过，首 token 恢复' if rotary else '原缓冲保持，解除和空闲审计通过，首 token 恢复'),True,base!=fault,True))
    if 'failure.txt' in sums:evidence['failure']=(p/'failure.txt').read_text()[-1100:]
    (OUT/(name+'-review.json')).write_bytes(pack(evidence))
    print(state,list(evidence['rows']),evidence.get('failure','')[-370:])
if __name__=='__main__':review(sys.argv[1])
