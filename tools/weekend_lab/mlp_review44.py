"""Replay the selected decoder positions independently of the installed primitive."""
from role_review24 import sha
from service_recovery20 import check


def samples(recipe, records):
    q4 = recipe['consumer'] == 'attn_hyper_connection'
    check(recipe['mode']=='mlp_rows' and recipe['role']=='mlp_output' and recipe['gain']==2 and
          (q4 or recipe['consumer']=='npu_hc_post'), 'MLP_RECIPE')
    result = {}
    partial = False
    for key,sample in records.items():
        if sample['detail']['code'] != 'CHANGED':
            continue
        m=sample['detail']['metrics']
        parts=m['segments']
        check(m['reader']==recipe['consumer'] and m['stride']==recipe['gain'] and
              m['branch'] in (('combine','combine_and_mix') if q4 else ('hc_post',)) and
              len(parts)==int(key.split('-')[0])==len(sample['per_request_output']) and
              all(sha(h) for h in [sample['source'],sample['output'],m['operand'],*sample['per_request_output']])
              and m['reference']==sample['source']!=m['operand'], 'MLP_HANDOFF')
        width = 2048 if q4 else 5120
        layout = [m['residual_shape'][0]]+([4*width] if q4 else [4,width])
        check(sha(m['residual']) and m['output_shape']==m['residual_shape']==layout and
              m['width']==width and m['channels']==4,'MLP_RESIDUAL')
        stop=valid=selected=changed=0
        for part in parts:
            a,b=part['first'],part['last']
            check(all(type(x) is int for x in (a,b,part['start'],part['stop'],part['changed'],part['selected'],
                                                          part['kept_nonzero']))
                  and 0<=a<=b and stop<=part['start']<part['stop']<=layout[0]
                  and b-a+1==part['stop']-part['start'], 'MLP_INTERVAL')
            expected=b//m['stride']-(a-1)//m['stride']
            check(0<=part['changed']<=part['selected']==expected and
                  0<=part['kept_nonzero']<=b-a+1-expected and
                  sha(part['source']) and sha(part['operand']) and
                  (not part['changed'] or part['operand']!=part['source']) and
                  (expected or part['operand']==part['source']), 'MLP_SELECTION')
            partial |= part['changed']>0 and part['kept_nonzero']>0
            stop=part['stop']
            valid+=b-a+1
            selected+=expected
            changed+=part['changed']
        check(m['valid_rows']==valid and m['selected_rows']==selected and m['kept_rows']==valid-selected
              and m['changed_rows']==m['changed']==changed>0, 'MLP_COUNTS')
        result[key]=m
    # A one-token decode may change all valid rows. Require a separate
    # same-sequence witness ruling out a whole-output zeroing operation.
    check(partial, 'MLP_MISSING_RETAINED_CONTROL')
    return result
