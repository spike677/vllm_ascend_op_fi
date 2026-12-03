"""Read-only B8 recovery joins: real request state, complete hidden/logit slices."""
import hashlib,json,re


def logical(prompt):
    return hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest()


class RequestRows:
    def __init__(self,runner):self.runner=runner;self.pending=None;self.rows=[];self.calls=0

    def identities(self):
        ids=list(self.runner.input_batch.req_ids)
        if not ids or len(ids)!=len(set(ids)):raise ValueError('B8_REAL_REQUEST_IDS_REQUIRED')
        result=[]
        for rid in ids:
            req=self.runner.requests[rid];prompt=list(req.prompt_token_ids);position=len(req.output_token_ids)
            if not prompt or getattr(req,'mm_features',None) or not 0<=position<4:
                raise ValueError('B8_TEXT_SINGLE_CHUNK_POSITION_REQUIRED')
            result.append(dict(request_id=rid,logical_request=logical(prompt),position=position,
                prompt_length=len(prompt),count=len(prompt) if position==0 else 1))
        if len({r['logical_request'] for r in result})!=len(result):raise ValueError('B8_DUPLICATE_PROMPT_AMBIGUOUS')
        return result

    def observe(self,kind,values):
        import torch
        from fault_injection.sites.mla28 import fingerprint
        tensors=[x for x in values if torch.is_tensor(x)]
        ids=self.identities()
        def record(x):return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=fingerprint(x),finite=bool(torch.isfinite(x).all().item()))
        if kind=='hidden':
            if self.pending is not None:raise ValueError('B8_HIDDEN_WITHOUT_LOGITS')
            total=sum(r['count'] for r in ids)
            if not tensors or any(x.ndim!=2 or x.shape[0]!=total for x in tensors):
                raise ValueError('B8_HIDDEN_FULL_REQUEST_INTERVALS_UNPROVEN')
            offset=0;self.calls+=1
            for row in ids:
                row.update(call=self.calls,offset=offset,hidden=[record(x[offset:offset+row['count']]) for x in tensors])
                offset+=row['count']
            self.pending=ids
        else:
            if self.pending is None or any(row[k]!=now[k] for row,now in zip(self.pending,ids) for k in ('request_id','logical_request','position')) or len(ids)!=len(self.pending):
                raise ValueError('B8_HIDDEN_LOGITS_REQUEST_JOIN_CHANGED')
            if len(tensors)!=1 or tensors[0].ndim!=2 or tensors[0].shape[0]!=len(ids):
                raise ValueError('B8_COMPLETE_LOGITS_ROW_JOIN_UNPROVEN')
            for index,row in enumerate(self.pending):row['logits']=[record(tensors[0][index:index+1])]
            self.rows.extend(self.pending);self.pending=None

    def finish(self):
        if self.pending is not None:raise ValueError('B8_HIDDEN_WITHOUT_LOGITS')
        return self.rows


def normalized(trace):
    """Exclude only batch packing/ephemeral IDs, never numerical content."""
    result=[]
    for rank in sorted(trace,key=lambda r:r['rank']):
        rows=rank.get('request_rows')
        if not isinstance(rows,list) or len(rows)!=32:raise ValueError('B8_REQUEST_POSITION_ROWS_REQUIRED')
        logicals={r['logical_request'] for r in rows}
        if len(logicals)!=8:raise ValueError('B8_EIGHT_REAL_REQUESTS_REQUIRED')
        for key in logicals:
            request=[r for r in rows if r['logical_request']==key]
            if sorted(r['position'] for r in request)!=[0,1,2,3] or len({r['request_id'] for r in request})!=1:
                raise ValueError('B8_COMPLETE_REQUEST_POSITIONS_REQUIRED')
        for call,whole in enumerate(rank['hidden'],1):
            assigned=sorted((r for r in rows if r['call']==call),key=lambda r:r['offset']);offset=0
            if not assigned or len(assigned)!=rank['logits'][call-1][0]['shape'][0]:raise ValueError('B8_CALL_ROW_JOIN_MISSING')
            for row in assigned:
                expected=row['prompt_length'] if row['position']==0 else 1
                if row['offset']!=offset or row['count']!=expected or len(row['hidden'])!=len(whole):raise ValueError('B8_FULL_HIDDEN_COVERAGE_REQUIRED')
                if any(part['shape']!=[expected,*full['shape'][1:]] or part['dtype']!=full['dtype'] for part,full in zip(row['hidden'],whole)):
                    raise ValueError('B8_HIDDEN_SLICE_SHAPE_MISMATCH')
                if len(row['logits'])!=1 or row['logits'][0]['shape']!=[1,*rank['logits'][call-1][0]['shape'][1:]] or row['logits'][0]['dtype']!=rank['logits'][call-1][0]['dtype']:raise ValueError('B8_LOGITS_SLICE_SHAPE_MISMATCH')
                for part,full in zip(row['hidden']+row['logits'],whole+rank['logits'][call-1]):
                    if full['finite'] and not part['finite']:raise ValueError('B8_SLICE_FINITE_CONTRADICTION')
                for tensor in row['hidden']+row['logits']:
                    if type(tensor.get('finite')) is not bool or not isinstance(tensor.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',tensor['sha256']):raise ValueError('B8_COMPLETE_SLICE_FINGERPRINT_REQUIRED')
                offset+=expected
            if any(t['shape'][0]!=offset for t in whole):raise ValueError('B8_FULL_HIDDEN_COVERAGE_REQUIRED')
        if {r['call'] for r in rows}!=set(range(1,len(rank['hidden'])+1)):raise ValueError('B8_CALL_ROW_JOIN_MISSING')
        result.append(dict(rank=rank['rank'],requests=[{k:r[k] for k in ('logical_request','position','hidden','logits')}
            for r in sorted(rows,key=lambda r:(r['logical_request'],r['position']))]))
    return result
