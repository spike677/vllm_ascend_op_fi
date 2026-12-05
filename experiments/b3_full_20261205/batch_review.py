"""B8 review joins actual scheduler frames, ranks and completion indices."""


def choices_by_index(response,size=8):
    choices=response.get('choices',[])
    if response.get('status')=='NONFINITE_RESULT':
        if choices:raise ValueError('B3_BATCH_NONFINITE_RESPONSE_CONTRADICTION')
        return None  # Text was not returned; never call this an answer change.
    if (len(choices)!=size or any(type(c.get('index')) is not int for c in choices) or
            sorted(c['index'] for c in choices)!=list(range(size))):
        raise ValueError('B3_BATCH_CHOICE_INDEX_SET')
    return {c['index']:c for c in choices}


def joined_frames(by_rank,request_ids,members):
    wanted=set(request_ids)
    if len(wanted)!=8 or len(request_ids)!=8 or not all(isinstance(x,str) and x for x in wanted):
        raise ValueError('B3_BATCH_EIGHT_ACTUAL_IDS')
    if set(by_rank)!=set(members) or len(members)!=len(set(members)):
        raise ValueError('B3_BATCH_RANK_SET')
    canonical=None;coverage=set();cohorts=[]
    for rank in members:
        document=by_rank[rank]
        if document.get('complete') is not True or document.get('dropped')!=0:
            raise ValueError('B3_BATCH_FRAME_TRUNCATED')
        relevant={}
        for frame in document['frames']:
            ids=set(frame['scheduled'])
            if not ids.intersection(wanted):continue
            if (frame['rank']!=rank or frame.get('failure') or not ids<=wanted or
                    any(type(n) is not int or n<1 for n in frame['scheduled'].values())):
                raise ValueError('B3_BATCH_FRAME_IDENTITY_OR_FAILURE')
            sequence=frame['sequence']
            if sequence in relevant:raise ValueError('B3_BATCH_DUPLICATE_FRAME')
            counts=frame['target_count_delta']
            if len(ids)>1:
                if not counts or any(len(c)!=3 or c[0]<=0 or c[1]<=0 or c[2]!=0 for c in counts):
                    raise ValueError('B3_BATCH_REAL_CONSUMER_UNPROVEN')
                if rank==members[0]:
                    coverage.update(ids);cohorts.append(dict(sequence=sequence,requests=list(frame['scheduled'])))
            relevant[sequence]=(tuple(frame['scheduled'].items()),frame['owner'],frame['generation'],frame['recipe_sha256'])
        if not relevant:raise ValueError('B3_BATCH_NO_ACTUAL_FRAMES')
        if canonical is not None and relevant!=canonical:raise ValueError('B3_BATCH_CROSS_RANK_FRAME_MISMATCH')
        canonical=relevant
    if coverage!=wanted:raise ValueError('B3_BATCH_NOT_ALL_REQUESTS_CONSUMED_IN_SHARED_FRAME')
    return dict(status='SCHEDULER_JOIN_PASSED',requests=sorted(coverage),cohorts=cohorts,
                max_actual_batch=max(len(c['requests']) for c in cohorts),qualification_granted=False)
