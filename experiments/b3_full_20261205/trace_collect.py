"""Bounded all-rank trace extraction after clean; no injection or qualification.

Ranks can have unequal event counts (notably vocabulary ownership). Each gets
its own cursor; finished ranks stay at EOF while the remaining ranks advance.
The caller records every raw RPC result, including a rejected/incomplete reply.
"""
import json
from trace_review import require,review_group


def collect(rpc,save,*,expected_identities,allow_legal_writer=False,limit=128,max_bytes=64<<20,max_calls=513):
    require(bool(expected_identities),'GROUP_EMPTY')
    require(type(limit) is int and 1<=limit<=128,'PAGE_SIZE')
    require(type(max_calls) is int and 1<=max_calls<=513 and type(max_bytes) is int and max_bytes>0,'COLLECTION_BUDGET')
    members=set(expected_identities);cursors={r:0 for r in members};done=set();pages={r:[] for r in members};summaries={}
    total=0
    for index in range(max_calls):
        payload=dict(cursors={str(r):cursors[r] for r in sorted(members)},limit=limit)
        response=rpc('acceptance_trace',payload)
        save(index,payload,response)
        total+=len(json.dumps(response,sort_keys=True,allow_nan=False).encode())
        require(total<=max_bytes,'COLLECTION_BYTE_BUDGET')
        rows=response.get('ranks',[])
        require(response.get('exit_code')==0 and isinstance(rows,list) and len(rows)==len(members) and
            all(isinstance(r,dict) and type(r.get('rank')) is int and r.get('ok') is True for r in rows) and
            {r['rank'] for r in rows}==members,'GROUP_RANKS')
        for row in rows:
            rank=row['rank'];page=row['value'];summary=page.get('summary')
            require(page.get('identity')==expected_identities[rank],'IDENTITY')
            require(isinstance(summary,dict) and summary.get('identity')==expected_identities[rank],'IDENTITY')
            if rank not in summaries:summaries[rank]=summary
            require(summary==summaries[rank],'PAGE_IDENTITY_CHANGED')
            require(type(page.get('cursor')) is int and page['cursor']==cursors[rank],'CURSOR_GAP')
            events=page.get('events');require(isinstance(events,list) and len(events)<=limit,'PAGE_SIZE')
            if rank in done:
                require(not events and page.get('next_cursor') is None,'EOF_CHANGED');continue
            pages[rank].append(page)
            cursor=cursors[rank]+len(events);next_cursor=page.get('next_cursor')
            if next_cursor is None:
                require(cursor==summary.get('event_count'),'EVENT_COUNT');done.add(rank)
            else:
                require(bool(events) and type(next_cursor) is int and next_cursor==cursor,'NEXT_CURSOR')
            cursors[rank]=cursor
        if done==members:
            review=review_group(pages,expected_identities=expected_identities,allow_legal_writer=allow_legal_writer)
            return dict(review=review,pages=pages,rpc_calls=index+1,received_bytes=total,qualification_granted=False)
    raise ValueError('B3_TRACE_REVIEW_COLLECTION_CALL_BUDGET')
