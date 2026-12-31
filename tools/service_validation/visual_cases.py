"""Cold and repeated real image requests for the installed visual service."""
import base64
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ENDPOINT = '/v1/chat/completions'


def require(value, reason):
    if not value:
        raise ValueError('IMAGE_' + reason)


def cases(v41=False):
    # One fresh image per request. OFF and recovery use the exact last wave.
    return [[0], [1], [2]] if v41 else [[0], [1], [2, 3], [4, 5, 6]]


def images():
    doc = json.loads(Path('/trial/images.json').read_bytes())
    require(len(doc) == 7 and len({x['sha256'] for x in doc}) == 7, 'DISTINCT')
    for x in doc:
        raw = base64.b64decode(x['base64'], validate=True)
        require(raw.startswith(b'\x89PNG\r\n\x1a\n') and
                hashlib.sha256(raw).hexdigest() == x['sha256'], 'INPUT_IDENTITY')
    return doc


def request(image, n):
    url = 'data:image/png;base64,' + image['base64']
    content = [dict(type='image_url', image_url=dict(url=url)),
               dict(type='text', text='What colors are visible? Reply with just the color names.')]
    return dict(model='acceptance', messages=[dict(role='user', content=content)],
                max_tokens=n, ignore_eos=True, seed=42, temperature=0,
                logprobs=True, top_logprobs=5, return_token_ids=True,
                chat_template_kwargs=dict(enable_thinking=False))


# Same Qwen4 image template measured at 101 input tokens. These are
# request targets only. The actual branch comes from the two real QMMs.
BOUNDARY=(255,256,257,264,268,276,280)


def boundary_samples():
    return [[0],[1],[2],[3,4],[5,6]]


def boundary_request(image,index):
    item=request(image,4)
    item['messages'][0]['content'][1]['text']+=' blue'*(BOUNDARY[index]-101)
    return item


def previous_samples():
    # Each wave has a full prompt and a right-truncated prefix. The pair for
    # wave 0 also runs before enable and after clean on the same images.
    return [[0,1],[2,3],[4,5]]


def previous_request(image,index):
    """Vary the natural prefill suffix, never the scheduler or expert IDs."""
    require(type(index) is int and 0<=index<7,'PREVIOUS_INDEX')
    item=request(image,4)
    if index%2:
        # The native Qwen4 renderer rejects continue_final_message. The
        # requested suffix must instead be an intact post-expansion prefix.
        item.update(truncate_prompt_tokens=93,truncation_side='right')
    return item


def verify(protocol):
    for image in images():
        obj = protocol.model_validate(request(image,4))
        require(obj.return_token_ids and obj.logprobs and obj.top_logprobs == 5 and
                obj.max_tokens == 4 and obj.temperature == 0 and obj.ignore_eos and
                obj.messages[0]['content'][0]['type']=='image_url','WIRE')


def choice(data, n):
    c, = data['choices']
    ids = c.get('token_ids')
    require(c['index'] == 0 and type(ids) is list and len(ids) == n and
            all(type(i) is int and i >= 0 for i in ids), 'CHOICE')
    message = c['message']
    require(any(isinstance(message.get(k),str) for k in ('content','reasoning','reasoning_content')),
            'MESSAGE')
    return ids, message.get('content') or '', message.get('reasoning') or message.get('reasoning_content') or ''


def run(trial, label, indices, n):
    require(indices in cases(trial.V41) and n==4,'SCOPE')
    fixtures = images()

    def one(index):
        record = fixtures[index]
        dest = trial.OUT / (label + '-image-' + str(index))
        body = trial.request_json(ENDPOINT,request(record,n))
        t = time.monotonic()
        try:
            with urllib.request.urlopen(body, timeout=300) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            dest.with_suffix('.error').write_bytes(exc.read())
            raise
        end = time.monotonic()
        dest.with_suffix('.raw').write_bytes(raw)
        answer = json.loads(raw)
        tokens,text,reasoning = choice(answer,n)
        sha = lambda b: hashlib.sha256(b).hexdigest()
        return dict(id=answer['id'],image=record['sha256'],request_sha256=sha(body.data),
                    reply_sha256=sha(raw),started=t,ended=end,usage=answer['usage'],
                    tokens=tokens,text=text,reasoning=reasoning,
                    prompt_token_ids=answer.get('prompt_token_ids'))

    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        rows = list(pool.map(one,indices))
    require(len({r['id'] for r in rows}) == len(rows),'DUPLICATE_RESPONSE')
    result = dict(tokens=[r['tokens'] for r in rows],text=[r['text'] for r in rows],
                  prompts=[r['request_sha256'] for r in rows],started=t,ended=time.monotonic(),
                  duration=time.monotonic()-t,wire=rows,cached=None,
                  overlap=max(r['started'] for r in rows)<min(r['ended'] for r in rows))
    trial.save(label,result)
    return result

def shared_references(infer,label,samples,phase):
    """Retain same-input controls for candidate multi-request waves only."""
    require(phase in ('base','restored'),'SHARED_PHASE')
    selected=[]
    for i,items in enumerate(samples):
        if i and len(items)>1:
            infer(f'{label}-shared-{phase}-{i}',items)
            selected.append(i)
    return selected


def routed_samples():
    # Five 201-position pictures plus their decode steps fit the dedicated
    # routed trace limit. Both later waves are candidates, never presumed B2.
    return [[0],[1,2],[3,4]]


def ep_shared_samples():
    # Single-request controls, then multiple waves larger than the number
    # of engines. Actual eligibility still comes from each scheduler.
    return [[0],[1],[2,3,4,5],[3,5,1,4,0,6],[4,5,6]]

# V1 shared-FFN follow-up. Exercise the physical last reader on prefill
# without changing the service's replay settings. The installed catalogue and
# discovery remain intact. The isolated grant and transactions are narrower.
DIRECT = 'v41-shared-direct-v1'
ROUTED_DIRECT = 'v41-routed-direct-v1'
STACK_SHARED = 'q4-ep-stack-shared-v1'
QSA_SHARED = 'q4-dp-queries-shared-v1'
QSA_PREDECESSOR = 'qsa-main-previous-scale-tp2-v1'
PREDECESSOR_NAME = 'b3.row31.previous_token_scale'
QSA_INDIVIDUAL = 'q4-dp-queries-individual-v1'
STACK_INDIVIDUAL = 'q4-ep-stack-individual-v1'
# Fixed set of transient operations independent of cross-request scale sharing.
# The order of each existing installed reader contract is preserved.
INDIVIDUAL_NAMES = frozenset((
    'b3.row9.quant_saturation', 'b3.row10.scale_overestimate', 'b3.row11.activation_requant',
    'b3.row20.input_buffer_swap', 'b3.row31.scale_transfer_corruption', 'b3.row37.rounding_bias'))
DIRECT_NAMES = ('b3.row20.input_buffer_swap', 'b3.row31.scale_transfer_corruption')


SATURATION_SOAK = 'q4-saturation-continuity-v1'
BOUND_CYCLES = 'q4-bound-cycles-v1'
QUANT_DELTA = 'q4-bound-quant-v2'
EDGE_DELTA = 'q4-bound-scale-edge-v1'
TEXT_DELTA = 'q4-bound-text-v1'
ROUTE_DELTA = 'q4-bound-routes-v1'
ROUTE_DELTA_NAMES = ('b3.row7.expert_overflow','b3.row13.router_round')
VISUAL_DELTA = 'q4-bound-visual-v1'
VISUAL_DELTA_NAMES = ('b3.row16.visual_compute_precision','b3.row17.spatial_padding',
                      'b3.row32.visual_input_quant','b3.row20.visual_operand_quant','b3.row20.image_previous')


def visual_batches():
    # One fresh image per choice within each of the three observed waves.
    return [[0,1],[2,3],[4,5,6]]


def visual_plan(images):
    require(len(images)==7 and len({im['sha256'] for im in images})==7,'DISTINCT')
    result=[]
    for im in images:
        png=base64.b64decode(im['base64'], validate=True)
        require(png.startswith(b'\x89PNG\r\n\x1a\n') and hashlib.sha256(png).hexdigest()==im['sha256'],
                'INPUT_IDENTITY')
        result.append(hashlib.sha256(json.dumps(request(im,4),sort_keys=True).encode()).hexdigest())
    return dict(indices=visual_batches(),hashes=result)


ATTENTION_DELTA = 'q4-bound-attention-v1'
ATTENTION_DELTA_NAMES = ('b3.row26.attention_destination','b3.row28.attention_denominator_proxy')
ROLES_DELTA = 'q4-bound-roles-v1'
ROLES_DELTA_NAMES = ('b3.row7.mlp_contribution_loss','b3.row3.activation_precision','b3.row24.sampling_noise_bias')
TAIL_DELTA = 'q4-bound-tail-v1'
TAIL_DELTA_NAMES = ('b3.row41.kv_tail_corruption',)
CACHE_DELTA = 'q4-bound-cache-v1'
CACHE_DELTA_NAMES = ('b3.row14.key_integer_quant.token_post','b3.row15.alias_write_loss',
                     'b3.row40.kv_misdirect.in_block')
# Only the grant is smaller than the inventory of the installed candidate.
TEXT_DELTA_NAMES = ('b3.row6.position_clip', 'b3.row22.position_row_swap',
                    'b3.row30.norm_variance_over', 'b3.row30.norm_variance_under')
QUANT_NAMES = ('b3.row10.batch_scale_crowding', 'b3.row10.scale_overestimate',
               'b3.row31.scale_transfer_corruption', 'b3.row37.rounding_bias')
NORM_ONLY = 'q4-norm-output-v1'
BOUND_NAMES = ('b3.row9.quant_saturation', 'b3.row20.input_buffer_swap', 'b3.row11.activation_requant')


EXTENDED_NAMES = BOUND_NAMES+QUANT_NAMES+(PREDECESSOR_NAME,)


def norm_only_profile(profile):
    return type(profile.get('api_count')) is int and profile == dict(
        model='q4', operation='dedicated-visual', protocol='q4-dp-text', api_count=1, exercise=NORM_ONLY)


def saturation_waves(registry):
    # Each list is a bounded client wave. Only the Worker can attest the
    # scheduler batch. Keep the same first/last probe for post-limit checks.
    waves = [[0], [1,2], list(range(8)), [8]]
    if not registry:
        # Eight serial requests exercise 528 tokens without assuming how
        # load balancing assigns them. Verify the observed steps separately.
        waves.extend([[i] for i in range(9,17)])
    return waves + [list(range(8))]


def saturation_request(doc, index):
    require(type(index) is int and 0 <= index < 17, 'SATURATION_INDEX')
    data = route_request(doc,index % 8)
    text = data['messages'][0]['content'][1]
    if index == 8:
        text['text'] = 'List some colors after this example.' + ' blue' * 4352
    elif index > 8:
        text['text'] += f' Include example {index}.'
        data['max_tokens'] = 66
    return data


def direct_targets(task, names, exercise):
    if exercise == NORM_ONLY:
        # Discovery still describes every text variant. Limit only this trial's grant.
        from fault_injection.b3.service_catalogue import TEXT_CONTRACTS
        target = 'b3.row18.norm_output'
        require(task == 'q4-dp-text' and len(names) == len(set(names))
                and set(names) == set(TEXT_CONTRACTS) and target in names, 'NORM_ONLY_TARGET')
        return [target]
    if exercise==EDGE_DELTA:
        require(task=='q4-combined' and tuple(names)==EXTENDED_NAMES,'EDGE_DELTA_TARGETS')
        return [PREDECESSOR_NAME]
    if exercise in (TEXT_DELTA,CACHE_DELTA,ROUTE_DELTA,TAIL_DELTA,ROLES_DELTA,ATTENTION_DELTA,VISUAL_DELTA):
        require(task=='q4-combined' and tuple(names) in (BOUND_NAMES+QUANT_NAMES,EXTENDED_NAMES),'TEXT_DELTA_TARGETS')
        return list(VISUAL_DELTA_NAMES if exercise==VISUAL_DELTA else ATTENTION_DELTA_NAMES if exercise==ATTENTION_DELTA else ROLES_DELTA_NAMES if exercise==ROLES_DELTA else TAIL_DELTA_NAMES if exercise==TAIL_DELTA else ROUTE_DELTA_NAMES if exercise==ROUTE_DELTA else
                    CACHE_DELTA_NAMES if exercise==CACHE_DELTA else TEXT_DELTA_NAMES)
    if exercise in (BOUND_CYCLES,QUANT_DELTA):
        names=tuple(names)
        require(task=='q4-combined' and names in (BOUND_NAMES,BOUND_NAMES+QUANT_NAMES,EXTENDED_NAMES),'BOUND_TARGETS')
        if exercise==QUANT_DELTA:
            require(names in (BOUND_NAMES+QUANT_NAMES,EXTENDED_NAMES),'DELTA_TARGETS')
            return list(QUANT_NAMES)
        return list(BOUND_NAMES)
    if exercise==QSA_PREDECESSOR:
        require(task=='qsa-readers' and len(names)==len(set(names)) and PREDECESSOR_NAME in names,
                'PREDECESSOR_ROSTER')
        return [PREDECESSOR_NAME]
    if exercise == SATURATION_SOAK:
        if task == 'q4-combined':
            require(list(names)==['b3.row9.quant_saturation'], 'COMBINED_TARGET')
            return list(names)
        require(task in ('q4-dp-queries','q4-ep-stack') and len(names)==len(set(names))
                and set(names)==INDIVIDUAL_NAMES | {'b3.row10.batch_scale_crowding'},'SOAK_TARGET')
        return ['b3.row9.quant_saturation']
    if (task, exercise) in (('q4-dp-queries', QSA_INDIVIDUAL), ('q4-ep-stack', STACK_INDIVIDUAL)):
        require(len(names) == len(set(names)) and
                set(names) == INDIVIDUAL_NAMES | {'b3.row10.batch_scale_crowding'}, 'INDIVIDUAL_SELECTOR')
        return [n for n in names if n in INDIVIDUAL_NAMES]
    subset = {('q4-dp-queries', QSA_SHARED): ('b3.row10.batch_scale_crowding',),
              ('q4-ep-stack', STACK_SHARED): ('b3.row10.batch_scale_crowding',),
              ('v41-batched-shared', DIRECT): DIRECT_NAMES,
              ('v41-batched-routed', ROUTED_DIRECT): DIRECT_NAMES[:1]}.get((task, exercise))
    require(subset and len(names) == len(set(names)) and
            all(name in names for name in subset), 'DIRECT_SELECTOR')
    return list(subset)


def direct_request(index):
    require(type(index) is int and 0 <= index < 7, 'DIRECT_INDEX')
    words = ('copper and zinc', 'a lake and a river', 'warm and cold air',
             'trains and bicycles', 'a cube and a sphere', 'a violin and a piano',
             'a sunflower and a rose')
    question = ('Give a specific example of a property that distinguishes ' + words[index] +
                '. Keep the explanation short. Start with the name of the first object and '
                'describe it before you explain what makes the second object different. '
                'Use a single clear sentence, without a heading or a table.')
    return dict(model='acceptance', messages=[dict(role='user', content=question)],
                max_tokens=4, ignore_eos=True, seed=42, temperature=0,
                logprobs=True, top_logprobs=5, return_token_ids=True,
                chat_template_kwargs=dict(enable_thinking=False))


def direct_inputs(tokenizer):
    records = []
    for index in range(7):
        req = direct_request(index)
        ids = tokenizer.apply_chat_template(req['messages'], enable_thinking=False)
        require(2 <= len(ids) <= 128 and all(type(i) is int and i >= 0 for i in ids), 'DIRECT_SIZE')
        records.append(dict(input_sha256=hashlib.sha256(json.dumps(req,sort_keys=True).encode()).hexdigest(),
                            ids=ids))
    require(len({tuple(x['ids']) for x in records}) == len(records), 'DIRECT_PROMPTS')
    return records

def previous_render(protocol, renderer):
    """Replay the installed post-expansion branch on the measured fixture geometry."""
    from types import SimpleNamespace
    result=[]
    # qprod105b's 101 positions include an image at [17,81).
    for index,image in enumerate(images()):
        req=protocol.model_validate(previous_request(image,index))
        require(req.add_generation_prompt and not req.continue_final_message and
                req.return_token_ids and req.max_tokens==4,'PREVIOUS_REQUEST')
        params=req.build_tok_params(SimpleNamespace(max_model_len=8192))
        span=SimpleNamespace(offset=17,length=64)
        inp=dict(type='multimodal',prompt_token_ids=list(range(101)),mm_placeholders={'image':[span]})
        renderer._truncate_expanded_prompt(SimpleNamespace(tokenizer=None),inp,params)
        length=93 if index%2 else 101
        require(inp['prompt_token_ids']==list(range(length)) and
                inp['mm_placeholders']['image']==[span] and length>=span.offset+span.length,
                'PREVIOUS_TRUNCATION')
        result.append(length)
    return dict(geometry_only=True,lengths=result,offset=17,image_tokens=64)


ROUTE_WAVES='q4-route-paired-1-2-8-3.v1'


def route_detail(reports):
    """Keep a full receipt requirement even if live aggregate counters advance."""
    for r in reports:
        if 'stream' not in r:
            continue
        kept=len(r['records'])
        done=r['completed_steps']
        require(kept==done and r.get('replayed_steps',kept)==done
                and r.get('retained_steps')==done and r['sample_complete'] is True,
                f"EP_ROUTE_DETAIL {kept}/{done} {r.get('detail_limit','missing')}")


def route_waves():
    # A requested width is not a scheduler observation. Reuse the first
    # three prompts within each phase, then reverse their submission order.
    return [[0],[1,2],[3,4,5,6,7,0,1,2],[2,1,0]]


def route_request(doc,index):
    require(type(index) is int and 0<=index<8 and len(doc)==7,'ROUTE_CASE')
    data=request(doc[index if index<7 else 0],4)
    if index==7:
        # A distinct question on the first image, not an eighth image.
        data['messages'][0]['content'][1]['text']='Which colors can you see? Answer with color names only.'
    return data


def route_hashes(doc):
    hashes=[hashlib.sha256(json.dumps(route_request(doc,i),sort_keys=True).encode()).hexdigest()
            for i in range(8)]
    require(len(set(hashes))==8,'ROUTE_INPUTS')
    return [[hashes[i] for i in wave] for wave in route_waves()]


def bound_waves(name):
    """Short differential probes. Client batches are not scheduler observations."""
    if name==PREDECESSOR_NAME:
        return [[0,1,2],[3,4],[6,5,1,0,2,3,4]]
    require(name in BOUND_NAMES+QUANT_NAMES, 'BOUND_NAME')
    if name == QUANT_NAMES[0]:
        # Single controls, then repeated large client waves. Only the
        # production and dispatch records can establish shared batches.
        return [[0], [1,2], [3,4,5,6,7,0,1,2], [7,0,1,2,3,4,5,6], [2,1,0,7,6,5,4,3]]
    if name == BOUND_NAMES[1]:
        # Keep both full/truncated pairs flanking a single-source probe.
        first, middle, last = previous_samples()
        return [first, middle[:1], last]
    return route_waves()[:3]


def bound_request(doc, name, index):
    if name==PREDECESSOR_NAME:
        return text_request(index,length=4)
    require(name in BOUND_NAMES+QUANT_NAMES, 'BOUND_NAME')
    if name == BOUND_NAMES[1]:
        return previous_request(doc[index], index)
    return route_request(doc, index)


def bound_hashes(doc, name):
    return [[hashlib.sha256(json.dumps(bound_request(doc, name, i), sort_keys=True).encode()).hexdigest()
             for i in wave] for wave in bound_waves(name)]

# Only linear text is a witness for position clipping. Avoid MRoPE image
# positions and use distinct leading text so warm-up cannot supply this prefix.
def text_waves(variant):
    if variant=='b3.row6.position_clip':
        return [[10],[11,1],[12,2]]
    return [[0],[1,2],[3,4,5]]


def text_request(index,*,length=4,variant=None):
    require(type(length) is int and length in (4,8),'TEXT_LENGTH')
    prompts=('Sort 6, 3, 8 in increasing order.', 'What color is a clear daytime sky?',
             'Add 16 and 18.', 'Name a fruit.', 'What comes after Monday?',
             'Which is smaller, 19 or 37?', 'What is two times four?')
    if index in (10,11,12):
        tag=('North','East','South')[index-10]
        prompt=tag+'. Read the list.'+' blue'*4098+' Which color occurs most often?'
    else:
        require(type(index) is int and 0<=index<len(prompts),'TEXT_INDEX')
        prompt=prompts[index]
    random=variant=='b3.row24.sampling_noise_bias' and index not in (2,5)
    return dict(model='acceptance', messages=[dict(role='user',content=prompt)],
                max_tokens=length,ignore_eos=True,seed=42,temperature=0.8 if random else 0,
                logprobs=True,top_logprobs=5,return_token_ids=True,
                chat_template_kwargs=dict(enable_thinking=False))


def text_hashes(variant,*,length=4):
    return [[hashlib.sha256(json.dumps(text_request(i,length=length,variant=variant),sort_keys=True).encode()).hexdigest()
             for i in group] for group in text_waves(variant)]

def saturation_progress(reports, *, expert):
    """Count valid rows once per producer stream, not once per layer or TP replica."""
    progress = []
    for report in reports:
        if expert:
            tracks = report['stream']
            values = {(s['completed'],s['tokens'],s['local_tokens'],s['physical_rows'],
                       s['peak_valid'],s['retained'],s['schedule']) for s in tracks}
            require(len(values)==1 and len(tracks)==len(report['paths']), 'SOAK_EXPERT_AXIS')
            (steps,global_rows,rows,physical,peak,kept,_), = values
            require(steps==report['completed_steps']==report['steps']
                    and 0<=rows<=global_rows<=physical and kept==len(report['records'])
                    and all(s['max_batched_tokens']>=s['peak_valid'] for s in tracks),
                    'SOAK_EXPERT_STREAM')
        else:
            axis=report['replica_axis']
            kept=len(axis['steps'])
            steps=report['events'].get('steps',0)
            require(steps==kept+axis['omitted'], 'SOAK_QSA_AXIS')
            # Each declared QKV/index reader sees the same valid prefix.
            valid=set(report['valid_rows'].values())
            require(len(valid)==int(steps>0), 'SOAK_QSA_ROWS')
            rows=next(iter(valid),0)
            peak=max((sum(b['counts']) for b in axis['steps']),default=0)
            physical=global_rows=None
        progress.append(dict(steps=steps,retained=kept,local_valid=rows,peak_observed=peak,
                             global_valid=global_rows,physical=physical))
    return progress


def saturation_proof(reports,waves,*,expert,registry):
    require(len(waves)==len(saturation_waves(registry)) and
            waves[-1]['progress']==saturation_progress(reports,expert=expert),'SOAK_INCOMPLETE')
    old,last=waves[-2:]
    require(all(len(w[k])==len(reports) for w in waves for k in ('hits','readers','progress')),
            'SOAK_MEMBERS')
    # An engine may be idle. Only count later work on the very rank which
    # returned a changed read. Never add a hit on one to a read on another.
    for before,after in zip(waves,waves[1:]):
        require(all(y>=x for k in ('hits','readers') for x,y in zip(before[k],after[k],strict=True))
                and all(y[k]>=x[k] for x,y in zip(before['progress'],after['progress'],strict=True)
                        for k in ('steps','local_valid','retained')),'SOAK_REGRESSION')
    growth=[i for i,(a,b) in enumerate(zip(old['progress'],last['progress'],strict=True))
            if b['steps']>a['steps'] and last['hits'][i]>old['hits'][i]
            and last['readers'][i]>old['readers'][i]]
    require(growth,'SOAK_NO_LATE_CONSUMPTION')
    if not registry:
        require(sum(s['local_valid'] for s in old['progress'])>4096,'SOAK_VALID_ROWS')
        require(max(s['steps'] for s in old['progress'])>256,'SOAK_SHORT')
        require(any(0<old['progress'][i]['retained']<old['progress'][i]['steps'] and
                    last['progress'][i]['retained']==old['progress'][i]['retained']
                    for i in growth),'SOAK_SAMPLE_NOT_EXHAUSTED')
    return dict(probe='registry-short' if registry else 'dcat-continuous',
                requested=[len(seq) for seq in saturation_waves(registry)],
                changed_after_probe=growth, final=last['progress'],qualification_granted=False)

TP_CONTINUITY = 'q4-tp-sum-32-v1'
TP_DECODE = 16


def tp_continuity(reports, prior, requests):
    """Blue TP2 only. Reconcile business calls independently of the finite numeric prefix."""
    require(len(reports)==2 and (prior is None or len(prior)==2)
            and type(requests) is int and 1<=requests<=3, 'TP_MEMBERS')
    proof=[]
    for rank,r in enumerate(reports):
        old=prior[rank] if prior else None
        kept=r['receipts']
        steps=r['steps']
        a=r['attempts']
        covered=sum(x['changed']>0 for x in kept)
        delta=r['changed_elements']-sum(x['changed'] for x in kept)
        require(r['rank_index']==rank and r['group']==[0,1] and r['monitor_active'] is True
                and r['native_proven'] is False and not r['first_failure'] and not r['rejected']
                and type(steps) is int and steps>=TP_DECODE and len(kept)==min(32,steps)
                and [x['step'] for x in kept]==list(range(1,len(kept)+1))
                and r['sums']==r['unchanged_sources']==r['readers']==a['consumed']==steps
                and r['missing']==r['refusals']==a['failed']==a['skips']==0
                and 0<=a['hits']-covered<=steps-len(kept)
                and delta>=a['hits']-covered and (delta==0)==(a['hits']==covered),
                'TP_CONSUMPTION')
        if old:
            require(kept[:len(old['receipts'])]==old['receipts'] and
                    r['group_name']==old['group_name'] and all(
                    r[k]!=old[k] for k in ('membership_sha256','digest')), 'TP_PREFIX')
        counts=r['batches']
        before=old['batches'] if old else {}
        require(set(before)<=set(counts)<={'1','2','3'} and
                all(type(c) is int and c>0 and c>=before.get(k,0) for k,c in counts.items())
                and sum(counts.values())==steps, 'TP_BATCHES')
        batches={k:c-before.get(k,0) for k,c in counts.items()}
        hits=a['hits']-(old['attempts']['hits'] if old else 0)
        total=steps-(old['steps'] if old else 0)
        require(0<hits<=total and r['changed_elements']-(old['changed_elements'] if old else 0)>=hits
                and all(int(k)<=requests for k,c in batches.items() if c)
                and sum(int(k)*c for k,c in batches.items())==requests*TP_DECODE,
                'TP_WAVE')
        for field in ('digest','membership_sha256'):
            v=r[field]
            require(len(v)==64 and all(c in '0123456789abcdef' for c in v),'TP_HASH')
        if steps==len(kept):
            require(hashlib.sha256(''.join(x['request'] for x in kept).encode()).hexdigest()==r['membership_sha256']
                    and hashlib.sha256(''.join(x['received']['sha256'] for x in kept).encode()).hexdigest()==r['digest'],
                    'TP_TRACE')
        proof.append(dict(steps=steps,added=total,retained=len(kept),omitted=steps-len(kept),
                          hits=hits,full_replay=steps==len(kept)))
    require(proof[0]['steps']==proof[1]['steps'] and all(reports[0][k]==reports[1][k]
            for k in ('group_name','digest','membership_sha256','batches')), 'TP_GROUP')
    return proof
