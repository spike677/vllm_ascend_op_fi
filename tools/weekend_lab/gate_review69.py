"""Shared expert activation evidence. Keep the actual shard separate from TP fanout."""
from service_trial21 import gate_wave, hex_id, require


def cross_check(rows, previous, waves, micro):
    reports={x['rank']:x['value']['report'] for x in rows}
    require(len(reports)==len(rows)==len(waves) and {w['rank'] for w in waves}==set(reports),
            'GATE_DUPLICATE_RANK')
    joined=gate_wave(reports,previous,micro=micro)
    for wave in waves:
        proof=joined['by_rank'][wave['rank']]
        require(all(wave[k]==proof[k] for k in ('attempts','consumed','skips','hits')),
                'GATE_WAVE_MISMATCH')
        # Only proven padding on a member with no eligible rows may skip.
        # A real multi-request forward is still required.
        wave['gate']=proof
        if not proof['valid']:
            wave['matched']=joined['verified'] and (wave['requests']==1 or wave['observed_max']>1)
    return reports


def samples(recipe, records, rank):
    reader=recipe['consumer']
    require(recipe['role']=='shared_gate' and recipe['mode']=='gate_precision'
            and recipe['gain']==1 and reader in ('npu_swiglu','npu_dequant_swiglu_quant'),
            'GATE_RECIPE')
    fused=reader=='npu_dequant_swiglu_quant'
    out={}
    for key,row in records.items():
        detail=row['detail']
        m=detail['metrics']
        require(m['member']==rank and m['tp']==2 and m['consumer']==reader and
                m['path']==('A8_INT_FUSED' if fused else 'LINEAR_WRAPPER') and
                m['input_dtype']==('torch.int32' if fused else 'torch.bfloat16') and
                m['significant_bits']==recipe['gain'] and m['width']>0 and
                m['output_shape']==[m['local_rows'],5120 if fused else 2048],
                'GATE_SAMPLE_BINDING')
        if m['layout']=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
            require(m['offset']==rank*m['local_rows'] and
                    m['local_rows']==(m['total']+1)//2,'GATE_LOCAL_RANGE')
        else:
            require(m['layout']=='TENSOR_PARALLEL' and m['offset']==0
                    and m['local_rows']==m['total'],'GATE_REPLICATED_RANGE')
        require(all(hex_id(v) for v in (row['source'],row['output'],m['activation']))
                and row['source']==m['post_source'] and
                (hex_id(m['scale']) and hex_id(m['down']) if fused
                 else m['scale'] is None and m['down'] is None),'GATE_SAMPLE_READER')
        segments=m['segments']
        require(len(row['per_request_output'])==len(segments) and
                all(hex_id(v) for v in row['per_request_output']), 'GATE_FRAGMENT')
        end=changed=changed_rows=valid=0
        for part in segments:
            a,b=part['start'],part['stop']
            require(end<=a<b<=m['local_rows'] and b+m['offset']<=m['total'] and
                    hex_id(part['gate']) and hex_id(part['used']) and
                    hex_id(part['up']) and part['up']==part['up_after']
                    and (part['used']!=part['gate'])==bool(part['changed'])
                    and 0<=part['changed_rows']<=b-a
                    and part['changed_rows']<=part['changed']<=part['changed_rows']*m['width'],
                    'GATE_SEGMENT')
            end=b
            changed+=part['changed']
            changed_rows+=part['changed_rows']
            valid+=b-a
        require((changed,changed_rows,valid)==(m['changed'],m['changed_rows'],m['valid_rows'])
                and detail['code']==('CHANGED' if changed else 'NO_OPERAND_CHANGE' if valid else 'EMPTY_SHARD'),
                'GATE_SAMPLE_COUNTS')
        if changed:
            out[key]=dict(step=row['step'],source=row['source'],output=row['output'],
                          fragments=row['per_request_output'],**m)
    require(out,'GATE_NO_CHANGED_SAMPLE')
    return out
