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
QSA_INDIVIDUAL = 'q4-dp-queries-individual-v1'
STACK_INDIVIDUAL = 'q4-ep-stack-individual-v1'
# Fixed set of transient operations independent of cross-request scale sharing.
# The order of each existing installed reader contract is preserved.
INDIVIDUAL_NAMES = frozenset((
    'b3.row9.quant_saturation', 'b3.row10.scale_overestimate', 'b3.row11.activation_requant',
    'b3.row20.input_buffer_swap', 'b3.row31.scale_transfer_corruption', 'b3.row37.rounding_bias'))
DIRECT_NAMES = ('b3.row20.input_buffer_swap', 'b3.row31.scale_transfer_corruption')


def direct_targets(task, names, exercise):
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
