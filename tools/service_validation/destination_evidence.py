"""Independent review for the two A2 residual-operand trials, scoped to TP2."""
NAME = 'b3.row26.attention_destination'
PUBLIC = 'attention.destination_misdirect'
ROLE = 'residual_destination'
MODE = 'attention_residual'
Q_READER = 'mlp_hyper_connection.combine_and_mix'
V_READER = 'npu_hc_post.residual'
Q_PATHS = ('combine_final', '_hc_combine_final_norm', '_hc_combine_final_norm_segmented')
V_PATHS = ('_C_ascend.npu_hc_post.default',)
Q_SOURCES = {
    'vllm_ascend.models.qwen4_exp.input_adapter': 'bdda88340c7918236214e1d63fed58f90ad5e32cbe32fa671f9394b10c19bc10',
    'vllm.model_executor.models.qwen3_next': '283ab0fae113d8521801ad8920138b6f91bc512d2f7ababfd84362136c139a7b',
    'vllm_ascend.models.qwen4_exp.capabilities': '6f1130d47747a4db8909a955fdbcf1d4ac586e7b0f5709c426a7b5b35ece434d',
    'vllm_ascend.device.hardware_profile': '9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125',
    'vllm.models.qwen4_exp.amd.qsa': 'e370279369fdcda929ccd92b0b5bc88d463e1790f52c17b3e2b0437221939389',
    'vllm.models.qwen4_exp.amd.model': '4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e',
    'vllm_ascend.models.qwen4_exp.hc_fused': 'ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24',
    'vllm_ascend.ops.triton.qwen4_exp.hc': '19c96a9a07b86128a19b17b892de7867d2cb09628fbae91d8dee0b3aa263c3f1',
    'vllm_ascend.models.qwen4_exp.gbsa': '4e073f6548df93ca4a552121f36f313c20556e423a9cc448009b80fba005dc38',
    'vllm_ascend.models.qwen4_exp.attention_dispatch': 'ae41a90fb1837993d0393d99c59d0eb2ca44e512b94b767892f92e46de7b39a0',
}
V_SOURCES = {
    'vllm_ascend.models.deepseek_v41.model': '3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1',
    'vllm_ascend.attention.dsa_v41': '9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579',
}


def require(condition, code):
    if not condition:
        raise ValueError('DESTINATION_' + code)


def digest(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def layer(micro):
    return 'language_model.model.layers.' + ('0' if micro else '3') + '.self_attn'


def recipe_check(recipe):
    micro = recipe['consumer'] == V_READER
    require(recipe['name'] == NAME and recipe['role'] == ROLE and recipe['row'] == 26
            and recipe['mode'] == recipe['handler'] == MODE and recipe['scope'] == layer(micro)
            and recipe['semantic_version'] == '3.0.0' and type(recipe['gain']) is int
            and recipe['gain'] == 1 and recipe['consumer'] in (Q_READER, V_READER), 'RECIPE')
    return micro


def admission(site, permit):
    if permit is None:
        require(site.get('reason') == 'ValueError SERVICE_READ_ONLY'
                and not site.get('permit'), 'READ_ONLY')
    else:
        require(digest(permit) and site.get('permit') == permit and not site.get('reason'),
                'TRIAL_PERMIT')


def site_check(group, micro, *, permit=None):
    require(set(group) == {'0', '1'}, 'TP2')
    heads, dim, width = (32, 512, 5120) if micro else (8, 256, 2048)
    take = min(heads, width // dim)
    dispatch = group['0']['dispatch']
    require(dispatch['sources'] == (V_SOURCES if micro else Q_SOURCES)
            and dispatch['model'] == ('v41' if micro else 'q4')
            and dispatch['consumer'] == (V_READER if micro else Q_READER)
            and dispatch['stage'] == ('before_inverse_rope' if micro else 'before_gate')
            and dispatch['group'] == [0, 1] and dispatch['unsharded_tokens'] is True
            and dispatch['channels'] == 4 and dispatch['channel'] == 0 and dispatch['width'] == width
            and dispatch['heads'] == heads * 2 and dispatch['head_dim'] == dim, 'DISPATCH')
    if not micro:
        require(dispatch['qsa'] == '41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f'
                and type(dispatch['hot']) is bool and type(dispatch['parent_fused']) is bool, 'QSA')
    for key, site in group.items():
        i = int(key)
        offset = i * heads
        owner = dict(rank=i, local_heads=[offset, offset+heads], source_heads=[offset, offset+take],
                     columns=take*dim, local_width=heads*dim, complete=take == heads)
        admission(site, permit)
        require(site['dispatch'] == dispatch
                and site['site'] == layer(micro) and site['role'] == ROLE and site['ownership'] == owner
                and site['method'] == ('V41Destination' if micro else 'Q4Destination')
                and site['operands']['heads'] == heads and site['operands']['head_dim'] == dim
                and site['operands']['source'] == ('DeepseekV41Attention' if micro else 'AscendQwen4ExpQSAAttention')
                and site['operands']['layer'] and site['replica'] is None and digest(site['witness']), 'SITE')


def totals(rpt, micro):
    calls = rpt['deliveries']
    counts = rpt['attempts']
    require(rpt['role'] == ROLE and rpt['mode'] == MODE and rpt['gain'] == 1
            and rpt['reader'] == (V_READER if micro else Q_READER) and not rpt['persistent_writes']
            and not any(rpt[k] for k in ('padding', 'missing', 'rejected', 'first_failure'))
            and set(calls).issubset(V_PATHS if micro else Q_PATHS)
            and all(type(n) is int and n > 0 for n in calls.values())
            and not counts['failed'] and counts['attempts'] == counts['consumed'] == sum(calls.values())
            == sum(rpt['batches'].values()) == counts['hits'] + counts['skips']
            and counts['skips'] == rpt['skipped'].get('NO_OPERAND_CHANGE', 0)
            and rpt['readers'] == sum(int(k.split('-')[0])*v for k, v in rpt['batches'].items())
            and digest(rpt['membership_sha256']), 'DELIVERY')


def wave(reports, previous, *, micro):
    require(set(reports) == set(previous) == {0, 1}, 'RANKS')
    rows = {}
    for rank, now in reports.items():
        totals(now, micro)
        before = previous[rank]
        prior = before.get('deliveries', {})
        changed = {k: n - prior.get(k, 0) for k, n in now['deliveries'].items()}
        hits = now['attempts']['hits'] - before.get('attempts', {}).get('hits', 0)
        require(set(prior) <= set(changed) and all(n >= 0 for n in changed.values())
                and 0 < hits <= sum(changed.values()) and sum(changed.values()) ==
                now['attempts']['attempts'] - before.get('attempts', {}).get('attempts', 0), 'STEP')
        rows[rank] = dict(calls=changed, hits=hits, consumed=sum(changed.values()),
                          membership=now['membership_sha256'])
    require(rows[0]['membership'] == rows[1]['membership'] and rows[0]['calls'] == rows[1]['calls']
            and reports[0]['batches'] == reports[1]['batches'], 'RANK_ALIGNMENT')
    return dict(verified=True, by_rank=rows, original_written=False, producer_pointer_changed=False)


def samples(recipe, records):
    micro = recipe_check(recipe)
    heads, dim, take = (32, 512, 10) if micro else (8, 256, 8)
    width = dim * take
    results = {}
    for key, record in records.items():
        detail = record['detail']
        m = detail['metrics']
        n = m['valid_rows']
        require(type(n) is int and n > 0 and m['channel'] == 0 and m['channels'] == 4
                and m['width'] == m['columns'] == width and m['heads'] == heads
                and m['selected_heads'] == take and m['head_dim'] == dim
                and m['layout'] == ([n, 4, width] if micro else [n, width*4])
                and m['untouched'] == n*3*width and m['original_written'] is False
                and m['producer_pointer_changed'] is False, 'LAYOUT')
        require(m['producer']['boundary'] == ('_forward_attention' if micro else '_dispatch_qsa')
                and m['producer']['stage'] == ('before_inverse_rope' if micro else 'before_gate')
                and (micro or type(m['producer']['plan']) is bool)
                and m['consumer'] in (V_PATHS if micro else Q_PATHS) and m['index'] == int(micro)
                and record['source'] == m['source'] and all(digest(s) for s in
                (m['residual'], m['argument'], m['projection'], m['source'], record['output'],
                 *record['per_request_output'])), 'READER')
        stop = 0
        for (start, end), count in zip(m['spans'], m['by_span'], strict=True):
            require(all(type(i) is int for i in (start, end, count)) and stop == start < end <= n
                    and 0 <= count <= (end-start)*width, 'SPAN')
            stop = end
        num = len(m['spans'])
        require(key == str(num) + ('-single' if num == n else '-multi')
                and stop == n and len(record['per_request_output']) == num
                and m['changed'] == sum(m['by_span']) and 0 <= m['changed_rows'] <= n
                and m['changed_rows'] <= m['changed'] <= m['changed_rows']*width
                and detail['code'] == ('CHANGED' if m['changed'] else 'NO_OPERAND_CHANGE')
                and (not m['changed'] or m['argument'] != m['residual']), 'CHANGE')
        results[key] = dict(m, step=record['step'], output=record['output'])
    require(any(len(m['spans']) > 1 and all(m['by_span']) for m in results.values()), 'MULTI_DELIVERY')
    return results


def cross_samples(measured):
    require(set(measured) == {'0', '1'} and measured['0'].keys() == measured['1'].keys(), 'SAMPLES')
    for key, m in measured['0'].items():
        require(all(m[k] == measured['1'][key][k] for k in
                    ('step', 'spans', 'producer', 'consumer', 'layout', 'selected_heads', 'index')),
                'SAMPLE_ALIGNMENT')

def off_control(formal, measured, wheel):
    """Check both complete same-order OFF answers against the two original cohorts."""
    if __package__:
        from .replay.comparison import compare_windows, diff, read_case
    else:
        from replay.comparison import compare_windows, diff, read_case
    result = compare_windows(formal, measured, wheel, persistent=False)
    get, sample, *_ = read_case(formal)
    prefix = 'attempt-0/' + MODE + '-'
    phases = ('cfe/base', 'cfe/restored', 'dcat/base', 'dcat/restored')
    cases = {label: sample(prefix + label) for label in phases}
    prompts = get(prefix + phases[0])['prompts']
    require(all(get(prefix + label)['prompts'] == prompts for label in phases), 'ORDER')
    support = {}
    for tag in ('plainq4', 'qtplain8'):
        read, take, info, *_ = read_case(tag)
        keys = [f'sequence-{i:02d}-{n}' for i in range(19) for n in (0, 5)] if tag == 'plainq4' else [
                f'paired-{i:02d}-{n}' for i in range(19) for n in ('base', 'restored')]
        require(all(read(k)['prompts'] == prompts for k in keys), 'PROMPTS')
        rows = [(k,take(k)) for k in keys]
        support[tag] = dict(archive=info['archive'], comparisons=len(rows),
                            complete_match={label:[k for k,r in rows if not diff(source,r)]
                                            for label,source in cases.items()})
    result['matched_plain'] = support
    return result


def review_control(contrast, review, pressure, joined, controls, digest):
    require(review['basis']=='PLAN v1.8 §5.2' and review['decision']=='state_verified'
            and review['finding'] and review['proven_cause'] is False
            and review['exact_tokens'] is contrast['exact'] is False
            and review['qualification_granted'] is False and review['contrast_sha256']==digest
            and review['formal_archive']==joined['formal_archive']==contrast['formal']
            and review['measurement_archive']==joined['measurement_archive']==contrast['measured']
            and review['pressure_archive']==pressure['archive'] and pressure['evidence']
            and not any(x['off_token_drift'] for x in pressure['evidence'])
            and controls['idle_within_control'] and all(controls['exact'].values())
            and not any(controls['repeat_after_clean'].values())
            and not any(controls['isolated_after_clean'].values()), 'STATE_REVIEW')
    require([(r['tag'],r['mode'],r['changed']) for r in contrast['cases']]
            == [('qd37','dcat',[]),('qd37','cfe',[0]),('qde37','dcat',[])], 'DIVERGENCE')
    for name in ('qtplain8','plainq4'):
        cohort = contrast['matched_plain'][name]
        matches = cohort['complete_match']
        require(cohort['comparisons']==38 and matches['cfe/base'] and matches['cfe/restored']
                and matches['dcat/base']==matches['dcat/restored']==matches['cfe/restored'],
                'UNSUPPORTED_OFF')
    return review['finding']
