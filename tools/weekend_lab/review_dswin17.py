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
        if mode==22:
            assert w['n']==64 and w['prefix'] and w['seen']==w['rotated']
            assert w['table']==control['table'] and len(set(w['table']))==3
            assert w['used']==[w['table'][k] for k in ([0,1,1] if live else [0,1,2])]
            assert w['prefix_rotated']==control['prefix_rotated']
            if live:
                assert w['tail_rotated'][0]==control['tail_rotated'][0] and w['tail_rotated'][1]!=control['tail_rotated'][1]
                assert w['tail']!=control['tail']
            return
        assert mode==6 and w['n']==4098 and w['prefix'] and w['seen']==w['rotated']
        assert w['table']==control['table'] and len(set(w['table']))==5
        assert w['used']==[w['table'][k] for k in ([2,0,1] if live else [2,3,4])]
        assert w['prefix_rotated']==control['prefix_rotated']
        if live:
            assert all(a!=b for a,b in zip(w['tail_rotated'],control['tail_rotated']))
            assert w['tail']!=control['tail']

def verify_destination(w,control,live):
    assert w['calls']==w['reader_calls']==w['reads']==1 and not w.get('gap')
    assert w['writes']==int(live) and w['redirected']==live and (w['changed']>0)==live
    assert w['unchanged'] and w['preserved'] and w['stable'] and w['restored']
    assert w['bytes_check']==[] and w['consumers']==['npu_hc_post']
    assert w['source']==w['actual_x']==control['source']
    assert w['before']==control['before'] and w['prior']==control['prior']
    assert (w['reader']!=w['before'])==live and (w['dest']!=w['prior'])==live
    assert w['dest']==(w['source'] if live else w['prior'])
    assert len(w['output'])==64 and w['observed']==[[w['output_shape'],w['residual_shape']]]

def verify_mass(w,control,live):
    assert w['scatter']==w['calls']==w['reads']==w['reader']==1 and not w.get('gap')
    assert w['restored'] and w['bytes_check']==[] and w['preserved'] and w['inverse']
    assert w['mask']==4 and w['right']==w['ratio']==0 and not w['sparse']
    assert w['valid']==[0] and w['page']>0 and w['different']==0 and w['delta']>0
    for k in ['mass','sink','normal','alternative','input_kv','prefix']:
        assert w[k]==control[k] and len(w[k])==64
    assert w['observed']==w['normal']!=w['alternative']
    assert w['bit_mismatches']==w['signed_zeros']<=w['actual_zero']
    assert w['writes']==int(live) and w['changed']==(w['delta'] if live else 0)
    assert w['used']==w['seen']==(w['alternative'] if live else w['normal'])
    assert w['consumers']==['inverse_partial_rotary']
    if live:assert w['output']!=control['output']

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
    destination=rev.startswith('dsdest-')
    mass=rev.startswith('dsmass-')
    if mass:modes={28:'首位置保留真实 sink 和分子，分母重复一次有效键贡献'}
    if destination:modes={26:'实际注意力投影输出改写至私有残差，由 npu_hc_post 消费'}
    if rotary:
        modes={15:'联合 KV 旋转写入独立副本，原别名未更新，散写与 MLA 使用旧值',6:'4095 位置保留，4096 和 4097 改读 cos/sin 第 0 和 1 行'}
    if rev.startswith('dsrow-'):
        rotary=True
        modes={22:'第 63 位置旋转错读第 62 行，其他位置不变'}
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
                control=sorted(obs['control'],key=lambda a:a['rank'])[w['rank']]
                if mass:verify_mass(w,control,phase=='inject')
                elif destination:verify_destination(w,control,phase=='inject')
                elif rotary:verify_rope(w,control,mode,phase=='inject')
                else:verify(w,mode,phase=='inject')
        site,={w['site'] for w in obs['control']+obs['live']}
        obs.update(base=base,fault=fault,after=base)
        evidence['rows'][mode]=dict(site=site,method=description,description='首位置分母重复，逆旋转实际读取' if mass else '双 rank 投影输出重定向，mHC 读取' if destination else '双 rank 旋转、实际散写与 MLA 读取通过' if rotary else '双 rank 私有输入实测，原缓冲未变',
            gap='局部参考与原输出逐位相符，未改动内核内部' if mass else '投影层目的地址改变，未验证 FIA 内核内部错误' if destination else '历史 K/V 末列与输入替换的对应关系待核' if mode==41 else '真实部署尚待验证',
            axes=axes('双 rank 写入、消费通过',description,'小样首 token '+('变化' if base!=fault else '未变化'),
                      ('请求内临时计算，解除和空闲审计通过，首 token 恢复' if rotary or mass else '原缓冲保持，解除和空闲审计通过，首 token 恢复'),True,base!=fault,True))
    if 'failure.txt' in sums:evidence['failure']=(p/'failure.txt').read_text()[-1100:]
    (OUT/(name+'-review.json')).write_bytes(pack(evidence))
    print(state,list(evidence['rows']),evidence.get('failure','')[-370:])
if __name__=='__main__':review(sys.argv[1])
