"""Review actual profile requests and B8 scheduler originals, never summaries."""
import base64,hashlib,json,re
from batch_request_ids import resolve_ids,INPUT_PROCESSOR_SHA256
from batch_review import choices_by_index,joined_frames


def require(ok,reason):
    if not ok:raise ValueError('L3_PROFILE_'+reason)


def expected_inputs(request,profile,questions,index,prefix=''):
    if profile=='vision':
        text=[p['text'] for m in request.get('messages',[]) for p in m.get('content',[])
              if isinstance(p,dict) and p.get('type')=='text']
        require(text==[prefix+questions[index]],'QUESTION_CHANGED')
        return
    def template(q):return '<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    if profile=='b8':
        require(not prefix,'BATCH_UNSUPPORTED_PREFIX')
        expected=[template(q) for q in questions]
    else:expected=template(prefix+questions[index])
    require(request.get('prompt')==expected,'QUESTION_CHANGED')


def request(path,label,members,profile,*,image_sha256=None):
    from rc1_l3_review import load,response,rows,request_proof
    if profile not in ('vision','b8'):
        result=request_proof(path,label,members)
        if profile=='8k':
            count=load(path/(label+'.json'))['response'].get('usage',{}).get('prompt_tokens')
            require(type(count) is int and 4096<count<=8192-result['request']['max_tokens'],'POSITION_THRESHOLD')
        result['request_count']=1
        return result
    doc=load(path/(label+'.json'));req=doc['request'];reply=doc['response']
    require(req.get('temperature')==0 and req.get('seed')==42 and req.get('max_tokens') in (4,8),'PARAMETERS')
    evidence=response(path/(label+'-evidence.json'));ranks=rows(evidence,members)
    structured=reply.get('status')=='NONFINITE_RESULT'
    if profile=='b8':
        require(isinstance(req.get('prompt'),list) and len(req['prompt'])==8,'EIGHT_PROMPTS')
        ids=resolve_ids(evidence,'cmpl-'+req['request_id'],members)
        join=load(path/(label+'-request-join.json'))
        require(join.get('source_sha256')==INPUT_PROCESSOR_SHA256 and
                join.get('choice_index_to_actual_id')=={str(i):v for i,v in enumerate(ids)},'CHOICE_ID_JOIN')
        choices=choices_by_index(reply);choices=[] if choices is None else [choices[i] for i in range(8)]
    else:
        urls=[part['image_url']['url'] for message in req.get('messages',[]) for part in message.get('content',[])
              if isinstance(part,dict) and part.get('type')=='image_url']
        require(len(urls)==1 and urls[0].startswith('data:image/png;base64,'),'IMAGE_REQUIRED')
        raw=base64.b64decode(urls[0].split(',',1)[1],validate=True)
        require(image_sha256 is not None and hashlib.sha256(raw).hexdigest()==image_sha256,'IMAGE_IDENTITY')
        ids=list(next(iter(ranks.values()))['value']['requests'])
        prefix='chatcmpl-'+req['request_id']
        require(len(ids)==1 and (ids[0]==prefix or ids[0].startswith(prefix+'-')),'VISUAL_REQUEST_ID')
        choices=reply.get('choices',[])
        if not structured:
            require(len(choices)==1 and choices[0].get('index')==0 and isinstance(choices[0].get('message',{}).get('content'),str),'VISUAL_CHOICE')
            choices=[dict(index=0,text=choices[0]['message']['content'],finish_reason=choices[0].get('finish_reason'))]
    lengths=[]
    if not structured:
        for choice in choices:
            count=len(choice.get('token_ids',[])) if profile=='b8' else reply.get('usage',{}).get('completion_tokens')
            require(type(count) is int and 0<count<=req['max_tokens'],'COMPLETION_COUNT')
            require(choice.get('finish_reason')=='stop' or (choice.get('finish_reason')=='length' and count==req['max_tokens']),'FINISH')
            lengths.append(count)
        require(sum(lengths)==reply.get('usage',{}).get('completion_tokens'),'TOTAL_TOKENS')
    else:require(not choices,'NONFINITE_CHOICES')
    hashes={};nonfinite=False
    for rank,row in ranks.items():
        requests=row['value']['requests'];require(set(requests)==set(ids),'REQUEST_SET')
        hashes[rank]=[]
        if structured:
            fault=reply.get('fault',{});proof={r['rank']:r for r in fault.get('ranks',[])}
            require(fault.get('code')=='INJECTED_NONFINITE_LOGITS' and fault.get('injection_attribution')=='PROVEN' and set(proof)==set(members),'NONFINITE_PROVEN')
            require(proof[rank]['evidence_sha256']==hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),'NONFINITE_SHA')
        for i,rid in enumerate(ids):
            steps=requests[rid]
            require((0<len(steps)<=req['max_tokens']) if structured else len(steps)==lengths[i],'LOGITS_STEPS')
            require(all(s.get('request_row_join') is True and re.fullmatch('[0-9a-f]{64}',s.get('logits_sha256','')) for s in steps),'FULL_LOGITS')
            hashes[rank].append([s['logits_sha256'] for s in steps])
            nonfinite|=any(s.get(k,0)>0 for s in steps for k in ('nan','posinf','neginf'))
    require(all(h==next(iter(hashes.values())) for h in hashes.values()),'RANK_LOGITS')
    require(nonfinite==structured,'NONFINITE_RESPONSE')
    return dict(request=req,choices=choices,hashes=hashes,nonfinite=nonfinite,ids=set(ids),seconds=doc['seconds'],request_count=len(ids))


def batch_frames(path,members,enabled,request_sets):
    from rc1_l3_review import response,rows
    by_rank={rank:dict(frames=[],complete=True,dropped=0) for rank in members};cursor=0;visited=[]
    while True:
        file=path/('frames-'+str(cursor)+'.json');visited.append(file.name)
        rr=rows(response(file),members);following=set()
        for rank,row in rr.items():
            value=row['value'];dest=by_rank[rank]
            for frame in value['frames']:
                expected=enabled[rank]['value']
                require(all(frame.get(k)==expected[k] for k in ('owner','generation','recipe_sha256')),'FRAME_OWNER')
            dest['frames']+=value['frames'];dest['complete']&=value['complete'];dest['dropped']=value['dropped']
            following.add(value['next_cursor'])
        require(len(following)==1,'FRAME_CURSOR_GROUP');following=following.pop()
        if following is None:break
        require(type(following) is int and following>cursor,'FRAME_CURSOR');cursor=following
    require(set(visited)=={p.name for p in path.glob('frames-*.json')},'FRAME_EXTRA_PAGE')
    return [joined_frames(by_rank,ids,members) for ids in request_sets]
