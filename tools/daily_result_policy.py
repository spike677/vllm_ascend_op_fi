"""Host-side daily result checks; warning is distinct from proven consumption."""


def require(ok, code):
    if not ok:
        raise ValueError(code)


def verification(value):
    status=value.get('status')
    if status=='HIT_AND_CONSUMER_PROVEN':
        return set()
    require(status=='HIT_OBSERVED_CONSUMPTION_PARTIAL','DAILY_INJECT_VERIFICATION_STATUS:'+str(status))
    require(value.get('code')=='DAILY_READER_UNRECOGNIZED_OUTPUT_CHANGED',
            'DAILY_PARTIAL_READER_REASON_MISSING')
    # Compare numerical rows at common generation positions, not response length.
    observations=[]
    for stage in ('baseline','fault'):
        ranks=value.get(stage,{}).get('output',{}).get('logits',[])
        require(sorted(r['rank'] for r in ranks)==[0,1],'DAILY_OUTPUT_RANK_SET')
        maps=[]
        for rank in ranks:
            result={}
            for row in rank['requests']:
                require(len(row['index'])==1 and row['index'][0] not in result,'DAILY_OUTPUT_CHOICE_DUPLICATE')
                steps=row['steps']
                require(bool(steps) and all(s.get('request_row_join') is True for s in steps),'DAILY_OUTPUT_ROW_JOIN')
                hashes=[s['logits_sha256'] for s in steps]
                require(all(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef') for h in hashes),'DAILY_OUTPUT_LOGITS_HASH')
                result[row['index'][0]]=hashes
            require(result and sorted(result)==list(range(len(result))),'DAILY_OUTPUT_CHOICE_COVERAGE')
            maps.append(result)
        require(maps[0]==maps[1],'DAILY_OUTPUT_RANK_LOGITS_DIFFER')
        observations.append(maps[0])
    require(set(observations[0])==set(observations[1]) and any(
            a!=b for i in observations[0] for a,b in zip(observations[0][i],observations[1][i])),
            'DAILY_READER_UNPROVEN_NO_DOWNSTREAM_CHANGE')
    warnings=value.get('warnings',[])
    require(warnings and all(w.get('code')=='CONSUMPTION_UNPROVEN' for w in warnings),'DAILY_READER_WARNING_SCOPE')
    return {(w['rank'],w['target']) for w in warnings}


def targets(query, proof):
    unproven=verification(proof)
    require(sorted(r['rank'] for r in query['ranks'])==[0,1],'DAILY_QUERY_RANK_SET')
    for row in query['ranks']:
        value=row['value']
        require(row['ok'] and value['targets'] and not value['failure'],'DAILY_TARGET_RUNTIME_FAILURE')
        for target in value['targets']:
            a,c,f=(target[k] for k in ('applied','consumed','failed'))
            require(all(type(n) is int and n>=0 for n in (a,c,f)),'DAILY_TARGET_INVALID_COUNTS')
            if a==c and a>0 and f==0:continue
            require((row['rank'],target['name']) in unproven and a>0 and c<=a,
                    'DAILY_TARGET_CONSUMPTION_UNPROVEN:'+target['name'])
    return sorted(unproven)
