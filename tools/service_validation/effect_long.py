"""Long-form effect calibration in one isolated lab instance. No product imports here."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time

if __package__:
    from .effect_questions import QUESTIONS
else:
    from effect_questions import QUESTIONS

NAME='effect.output_degrade'
LEVELS=('low','medium','high')
MODES=('greedy','random')
STAGES=('baseline','active','after')
# Old priming unchanged. One of the short cases deliberately ignores EOS,
# another stops at an actual newline. Keep them distinct in length metrics.
SHORT=(0,4,7,11)
TASKS=(
    ('reasoning','A library starts with 84 books. It lends out 27, gets 9 back and then buys 14 new books. Explain the calculation in three steps and finish with "Answer: <number>".'),
    ('open','Why can a metal spoon and a wooden spoon in the same kitchen feel different to the touch? Explain in three sentences for a teenager, mentioning both temperature and heat transfer.'),
    ('summary','Summarize the note in one sentence without inventing any details. Include the date, place, duration and attendance. Note: On 14 May the River Museum ran a 45-minute workshop for 18 students. The group made paper bridges.'),
    ('code','Return only Python code. Implement def triple_plus_one(x): for an integer x. Return three times x plus one. Use a single return statement, without imports, annotations, printing, comments or examples.'),
)


def plan(tok):
    line=list(tok.encode('\n',add_special_tokens=False))
    record={'short_indices':SHORT,'template':bool(getattr(tok,'chat_template',None)),
            'tokenizer_eos':getattr(tok,'eos_token_id',None),'newline':line}
    if len(line)!=1 or tok.decode(line)!='\n':
        raise ValueError('UNVERIFIED_NEWLINE')
    prompts=[QUESTIONS[i][1] for i in SHORT]
    for key,text in TASKS:
        prompts.append(tok.apply_chat_template([dict(role='user',content=text)],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if record['template'] else 'Question: '+text+'\nAnswer:')
    return dict(**record,prompts=prompts)


def payload(spec,model,mode,i):
    p=dict(model=model,prompt=spec['prompts'][i],temperature=0 if mode=='greedy' else 0.85,
           max_tokens=64 if i<len(SHORT) else 512,top_p=1.0,return_token_ids=True,
           seed=42+(SHORT[i] if i<len(SHORT) else 12+i))
    if i==1:
        p['stop_token_ids']=spec['newline']
    elif i==2:
        p['ignore_eos']=True
    elif i==5:
        p['min_tokens']=4
    return p


def local_plan():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('/model',local_files_only=True,trust_remote_code=True)
    return plan(tok)


def paired(api,deadline=None):
    spec=local_plan()
    api.save('matrix.json',spec)
    config=Path.home()/'.config/dcat/accuracy_injection_effects.json'
    original=config.read_bytes()
    api.require(json.loads(original)==dict(default=dict(model=api.MODEL,port=api.PORT)),
                'TRIAL_CONFIG')
    def wave(folder,stage):
        def generate(key):
            mode,i=key
            args=payload(spec,api.MODEL,mode,i)
            t=time.time()
            answer=api.request('/v1/completions',args,i%2,timeout=415)
            api.save(folder/f'{stage}-{mode}-{i}.json',dict(
                payload=args,requested_dp=i%2,response=answer,start=t,end=time.time()))
            api.require(len(answer['choices'])==1,'RESPONSE')
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(generate,[(k,i) for i in range(len(spec['prompts'])) for k in MODES]))
        api.require(api.request('/health'),'WAVE_HEALTH')
        print(folder.name,stage,'OK',flush=True)

    for level in LEVELS:
        folder=api.OUT/level
        folder.mkdir()
        registry=level=='medium'
        # The config is owned by this container alone. Change only while
        # off and keep each generation's exact declarations with its evidence.
        option=dict(**json.loads(original),effects={NAME:dict(level=level)})
        config.write_text(json.dumps(option),encoding='utf8')
        api.save(folder/'client.json',option)
        wave(folder,'baseline')
        def ctl(path,action):
            result=api.control(folder,path,action,NAME,registry)
            api.require(result.get('level')==level and result.get('effect')==NAME,'LEVEL')
            return result
        # Cover the entire active wave, three control calls and cleanup.
        api.require(deadline is None or deadline-time.monotonic()>415+3*175,'INSUFFICIENT_WINDOW')
        try:
            on=ctl('01-on','inject')
            wave(folder,'active')
            mid=ctl('02-active','query')
        finally:
            off=ctl('04-off','clean')
        idle=ctl('05-readback','query')
        time.sleep(0.5)
        proof=api.cycle([on,mid,off,idle],api.audit_lines(),api.GROUPS,api.MODEL)
        api.save(folder/'removed.json',proof)
        wave(folder,'after')
        check=ctl('06-confirm','query')
        time.sleep(0.5)
        follow=api.cycle([on,mid,off,check],api.audit_lines(),api.GROUPS,api.MODEL)
        api.require(follow==proof,'POST_QUERY')
        api.save(folder/'cycle.json',follow)
        print('CYCLE',level,follow,flush=True)
    config.write_bytes(original)
