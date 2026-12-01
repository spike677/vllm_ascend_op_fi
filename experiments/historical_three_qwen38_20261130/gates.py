"""New-study evidence gates. Missing evidence never grants admission."""
def schedule_signature(rank):
    return [{k:step.get(k) for k in ('counts','computed','lengths','decode','prompts')}
            for step in rank.get('schedule',[])]

def deterministic_repeats(runs):
    issues=[]
    if len(runs)<4:return {'passed':False,'issues':['FOUR_REPEATS_REQUIRED']}
    reference=None
    for run in runs:
        ranks=run.get('ranks',[])
        if sorted(r.get('rank') for r in ranks)!=[0,1]:
            issues.append('EXPECTED_TWO_RANKS');continue
        snapshot=[]
        for rank in sorted(ranks,key=lambda r:r['rank']):
            if not rank.get('schedule'):issues.append('SCHEDULE_MISSING')
            if not rank.get('logits') or not all(x.get('finite') and x.get('hidden_finite') for x in rank['logits']):
                issues.append('NONFINITE_OR_MISSING')
            snapshot.append((schedule_signature(rank),rank.get('logits')))
        snapshot.append([(o.get('text'),o.get('token_ids')) for o in run.get('outputs',[])])
        if reference is None:reference=snapshot
        else:
            if any(a[0]!=b[0] for a,b in zip(reference[:2],snapshot[:2])):issues.append('SCHEDULING_DIFFERS')
            if reference!=snapshot:issues.append('REPEATS_NOT_EXACT')
    return {'passed':not issues,'issues':sorted(set(issues))}

def eligible_alias(chain):
    required=('natural','shared_storage','target_is_view','consumer_reads_written_elements',
              'stable_both_ranks','single_layer_writer','safe_health_boundary')
    missing=[k for k in required if chain.get(k) is not True]
    return {'passed':not missing,'missing':missing}

def continuous_counts(ranks):
    if sorted(r.get('rank') for r in ranks)!=[0,1]:return False
    return all(isinstance(r.get('eligible'),int) and r['eligible']>0 and
               r['eligible']==r.get('native_hits')==r.get('qmm_consumed') and
               r.get('failed')==0 for r in ranks)

def blocksize_attribution(a,b):
    return (a.get('repeat_exact') is True and b.get('repeat_exact') is True
            and isinstance(a.get('fia_block_size'),int) and isinstance(b.get('fia_block_size'),int)
            and a['fia_block_size']!=b['fia_block_size']
            and b.get('first_difference')=='first_full_attention.fia.output'
            and b.get('fia_inputs_equal') is True and b.get('earlier_layers_equal') is True)


def capture_reference_valid(q):
    if not all(q.get(k) is True for k in ('repeat_exact','recovery_exact','counts_complete')):
        return False
    if q.get('status')=='ANSWER_ANOMALY_PROVEN':
        return bool(q.get('answer_anomaly_indices'))
    return q.get('status')=='LOGITS_CHANGE_ONLY' and q.get('logits_changed') is True


def numeric_answer_correct(text,reference):
    """Ignore presentation only; preserve ordered numeric content of fixed tasks."""
    import re
    expected=re.findall(r'-?\d+',reference)
    actual=re.findall(r'-?\d+',text)
    if len(expected)==1 and len(expected[0])>=20:
        return ''.join(actual)==expected[0]
    return bool(expected) and actual==expected


def eligible_quant_step(level,rows):
    """A shared-quant call cannot split prefill rows away from decode rows."""
    return level=='L3' or any(n>0 and c>=p for n,c,p in zip(rows['counts'],rows['computed'],rows['lengths']))
