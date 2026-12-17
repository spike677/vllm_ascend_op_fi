"""Audit controls with the same temperature and seed, separately from the greedy no-plugin control."""
import hashlib
import json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def single_sequence(doc, response, waves, *, categorical):
    """A whole RPC between two queries, not two snapshots from different requests.

    This establishes per-request consumption by counting all four draws in a
    non-speculative single-choice interval. It cannot directly observe kernel
    RNG keys or prove an exponent-noise path for a categorical implementation.
    """
    choices = response['choices']
    require(len(doc['prompts']) == len(doc['tokens']) == len(choices) == 1
            and doc['sampling'] == dict(temperature=0.8, seed=42, ignore_eos=True)
            and choices[0]['index'] == 0 and choices[0]['token_ids'] == doc['tokens'][0]
            and choices[0]['finish_reason'] == 'length', 'SAMPLER_SINGLE_CHOICE')
    n = len(choices[0]['token_ids'])
    prompt = choices[0]['prompt_token_ids']
    require(len(prompt) > 1 and n == 4 and response['usage']['completion_tokens'] == n
            and response['usage']['prompt_tokens'] == len(prompt), 'SAMPLER_SEQUENCE_LENGTH')
    require(len(waves) == 2 and len({w['membership'] for w in waves}) == 1,
            'SAMPLER_SEQUENCE_RANKS')
    for wave in waves:
        counts = wave['sampling']
        require(wave['requests'] == 1 and counts['verified'] and not counts['greedy']
                and counts['eligible'] == counts['valid'] == n
                and wave['consumed'] == wave['attempts'] == n + counts['discarded']
                and wave['hits'] == n and not wave['failed']
                and wave['histogram'].get('1-single') == n, 'SAMPLER_SEQUENCE_CALLS')
        if categorical:
            require(counts['changed'] == n, 'SAMPLER_SEQUENCE_CDF')
    return dict(seed=42, choices=1, draws=n, derived_prediction_positions=list(
        range(len(prompt)-1, len(prompt)-1+n)), private_period=1 if categorical else None,
        direct_rng_key_trace=False, payload_sha256=hashlib.sha256(
            json.dumps(choices[0]['token_ids']).encode()).hexdigest())


def report(tag, raw, hashes, proof, review, comparison, validator):
    require(proof['guard_ended'] and proof['archive']==comparison['enabled']==review['archive']
            and proof['build']['sha256']==review['build']['sha256'] and
            not proof['qualification_granted'] and review['release']['removed'],'SAMPLER_ARCHIVE')
    cases=[]
    for row in review['validated']:
        require(row['row']==24 and row['public']==validator.PUBLIC and row['audit'] and
                row['passed'] and row['recovered'] and not row['measured_native'],'SAMPLER_BASELINE')
        root='device/attempt-0/'+row['primitive']+'-'+row['mode']+'/'
        records={}
        ids={}
        for k in ('greedy-control','random-control-0','random-control-1','base','work-3','restored'):
            file=root+k+'.json'
            require(hashlib.sha256(raw[file]).hexdigest()==hashes[file],'SAMPLER_RECEIPT')
            ids[k]=hashes[file]
            records[k]=r=json.loads(raw[file])
            require(validator.request(r,greedy=k=='greedy-control')==12 and len(r['tokens'])==3
                    and all(len(v)==4 for v in r['tokens']),'SAMPLER_OUTPUTS')
        ordered=list(records.values())
        require(all(a['ended']<=b['started'] and a['prompts']==b['prompts']
                    for a,b in zip(ordered,ordered[1:])),'SAMPLER_TIMING')
        controls=[records[k]['tokens'] for k in ('random-control-0','random-control-1','base')]
        def difference(label):
            return [i for i,v in enumerate(records[label]['tokens']) if v!=controls[-1][i]]
        outside=[i for i,x in enumerate(records['restored']['tokens'])
                 if all(x!=xs[i] for xs in controls)]
        singles=[]
        for index in (0,1):
            stem=root+'work-'+str(index)
            for file in (stem+'.json',stem+'.raw'):
                require(hashlib.sha256(raw[file]).hexdigest()==hashes[file],'SAMPLER_INTERVAL_SHA')
                ids[file.rsplit('/',1)[-1]]=hashes[file]
            doc=json.loads(raw[stem+'.json'])
            validator.request(doc)
            require(doc['started']>=records['base']['ended'] and
                    doc['ended']<=records['work-3']['started'],'SAMPLER_INTERVAL')
            waves=[r['waves'][index] for r in row['ranks']]
            require(row['consumer'] in (validator.CDF[0],validator.EXP[0]),'SAMPLER_SEQUENCE_PATH')
            singles.append(single_sequence(doc,json.loads(raw[stem+'.raw']),waves,
                                           categorical=row['consumer']==validator.CDF[0]))
        cases.append(dict(sequences=singles,entry=row['mode'],outside=outside,receipts=ids,
                          distinct_before=[len({tuple(tokens[i]) for tokens in controls}) for i in range(3)],
                          clean_changes=difference('restored'),on_changes=difference('work-3')))
    require(len(cases)==2 and {r['entry'] for r in cases}=={'dcat','cfe'},'SAMPLER_ENTRIES')
    return dict(tag=tag,artifact=proof['build']['sha256'],archive=proof['archive'],
                comparison=comparison,random_controls=cases,qualification_granted=False,
                scope='Greedy service comparison without plugins. Random controls on the same idle service.')
