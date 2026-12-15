"""The real field path and private dummy trials never share proof identities."""
def check_mlp(w,c,live,*,fixture):
    assert __debug__ and w['fixture'] is fixture and w['mode']==c['mode'] in (3,39)
    assert w['restored'] and not w['bytes_check'] and not w.get('gap') and not w.get('error')
    assert w['calls']==w['reads']==w['gate_calls']==w['down_calls']==1
    assert w['writes']==int(live) and w['changed']==(w['delta'] if live else 0)
    assert w['original']==w['final'] and (w['original']!=w['weights'])==fixture
    assert w['gate_used']==w['sent'] and w['gate_nonzero'] and w['nz'] and w['delta']>0
    assert w['finite'] and w['operand']==w['used'] and w['operand_scale']==w['scale']
    assert w['consumers']==['npu_quant_matmul']
    for key in ('weights','original','x','gate_out','activation_scale','oracle','site','delta'):
        assert w[key]==c[key],key
    if w['mode']==3:
        assert w['before']==c['before']!=w['oracle']
        assert w['gate_used']==w['gate_out'] and w['scale']==c['scale']
        assert w['used']==(w['oracle'] if live else w['before'])
    else:
        b=w['overflow']
        assert b==c['overflow'] and b['width']==16 and b['contract_bits']==32
        assert w['delta']==b['distinct'] and b['worst_case']==b['k_total']*128**2<2**31
        assert 0<=b['k']<b['k_total'] and -32768<=b['prior']<=32767
        assert b['first']==b['prior']+b['add'] and not -32768<=b['first']<=32767
        assert b['wrapped_first']==(b['first']+32768)%65536-32768
        assert b['expected']==(b['real']+32768)%65536-32768!=b['real']
        assert w['sent']==(w['oracle'] if live else w['gate_out'])
        assert w['oracle']!=w['gate_out'] and w['used']==w['before']
        assert (w['before']!=c['before'] or w['scale']!=c['scale'])==live
    assert (w['output']!=c['output'])==live
