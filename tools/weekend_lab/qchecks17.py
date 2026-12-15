"""Independent post-close evidence checks for the decode and contribution trials."""
def validate(row,w,live):
    assert __debug__ and row in (7,26) and w['mode']==row and w['restored'] and not w['proof']
    assert w['reads']==w['calls']==len(w['steps'])==1 and w['writes']==int(live)
    assert not w.get('gap') and not w.get('error') and (w['changed']>0 if live else w['changed']==0)
    s,=w['steps']
    assert s['before']==s['restored'] and len(s['result'])==64
    if row==7:
        assert w['site']=='language_model.model.layers.3.mlp'
        assert s['reader'].startswith('language_model.model.layers.4.attn_hyper_connection.')
        assert s['shape']==[127,2048] and s['nonzero']>0
        assert s['nonzero']==(w['changed'] if live else s['received_nz'])
        assert s['seen']==s['used'] and (s['before']!=s['seen'])==live
        assert not live or s['received_nz']==0
    else:
        assert w['gbsa']==1 and s['aliases'] and s['length']==128 and s['shape']==[1,8,256]
        assert s['layout']=='PA_BBND' and s['reader']=='mlp_hyper_connection.combine_and_mix'
        assert s['redirected']==live and s['produced']==s['delivered'] and s['tail']
        assert s['private']==s['seen']==(s['produced'] if live else s['prior'])
        assert (s['prior']!=s['private'])==live
