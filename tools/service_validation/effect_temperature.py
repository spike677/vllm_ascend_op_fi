"""Locked, same-wave temperature pairs. This module only generates requests."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier
import time

VERSION='paired-temperature-1'
TEMPERATURES=(('greedy',0.0),('random',0.85))
STAGES=('baseline','active','after')
DEGRADE='effect.output_degrade'
PROSE=('effect.garbled','effect.repeat','effect.rare_char')
CAPS=(128,256,512)
# Solutions are evaluation data only. They never enter the server payload.
PROBLEMS=(
 ('library','reasoning','A library starts with 84 books. It lends out 27, gets 9 back and then buys 14 new books. How many books are in the library now?', '80'),
 ('gold','fact','What is the two-letter chemical symbol for gold on the periodic table? Give the symbol with the correct capitalization.', 'Au'),
 ('crates','arithmetic','A fruit shop buys 6 boxes of 24 pears each, removes 18 bruised pears and divides the rest equally among 7 baskets. How many pears go in each basket?', '18'),
 ('race','logic','Four runners finish without ties. Iris finishes before Leon. Maya finishes after Leon but before Nora. Who finishes third?', 'Maya'),
 ('trip','time','A train leaves at 09:35 and travels for 1 hour 48 minutes, then stops for 17 minutes. At what time does it leave the stop? Give the local time in HH:MM.', '11:40'),
 ('capital','fact','What is the capital city of Japan? Give its English name.', 'Tokyo'),
 ('price','arithmetic','A jacket is listed at 80 dollars. A store reduces the price by 25 percent, then applies a 10 percent tax to the discounted price. What is the total price in dollars?', '66'),
 ('cards','reasoning','A deck contains 5 red cards and 3 blue cards. Two cards are drawn without replacement. What is the probability that both cards are blue? Express the result as a reduced fraction.', '3/28'),
)
MORE=(
 '雨过天晴，孩子们站在操场上，看见天空中出现了一道彩虹。',
 '走到村口的小桥边，我听见桥下传来一阵轻轻的水声。',
 'Under the old oak tree, a small dog was waiting for',
 'After the rain stopped, the sun came out and the children saw',
)
def plan(prompts):
    if len(prompts)!=4 or len(set((*prompts,*MORE)))!=8:
        raise ValueError('PAIRED_PROMPTS')
    cases=[dict(key=k,topic=t,prompt='Question: '+q+'\nExplain your answer briefly. Finish with a separate line beginning with "Final answer = " followed by the result. End your response there.\nAnswer:',target=y)
           for k,t,q,y in PROBLEMS]
    prose=[dict(key='story'+str(i),topic='continuation',prompt=p)
           for i,p in enumerate((*prompts,*MORE))]
    trials=[dict(name=DEGRADE,cap=c,tag='degrade-'+str(c),cases=cases) for c in CAPS]
    trials.extend(dict(name=name,cap=48,tag=name.split('.')[1],cases=prose) for name in PROSE)
    return dict(version=VERSION,conditions=trials,mode_order=list(dict(TEMPERATURES)),wave_size=8)


def payload(trial,model,i,mode):
    return dict(model=model,prompt=trial['cases'][i]['prompt'],seed=42+i,
                temperature=dict(TEMPERATURES)[mode],top_p=1.0,ignore_eos=False,
                max_tokens=trial['cap'],return_token_ids=True)


def batch(k):
    return [(i,mode) for i in range(4*k,4*k+4) for mode,_ in TEMPERATURES]


def validate(api,request_type):
    spec=plan(api.PROMPTS)
    api.require(api.GROUPS==((0,1),) and api.meta['scope']==list(api.NAMES)
                and api.meta['temperature_pairs']==VERSION,'TEMPERATURE_LAYOUT')
    for trial in spec['conditions']:
        for k in (0,1):
            for i,mode in batch(k):
                raw=payload(trial,api.MODEL,i,mode)
                p=request_type(**raw)
                api.require(p.max_tokens==trial['cap'] and p.temperature==raw['temperature']
                    and not p.ignore_eos and not p.stop_token_ids and not p.stop
                    and p.return_token_ids and p.seed==42+i,'TEMPERATURE_ARGS')
    api.save('temperature.json',spec)


def paired(api,deadline):
    spec=plan(api.PROMPTS)
    api.save('temperature.json',spec)
    config=Path.home()/'.config/dcat/accuracy_injection_effects.json'
    api.require(json.loads(config.read_bytes())==dict(default=dict(model=api.MODEL,port=api.PORT)),
                'TRIAL_CONFIG')
    for trial in spec['conditions']:
        name=trial['name']
        folder=api.OUT/trial['tag']
        folder.mkdir()
        timeout={48:80,128:155,256:210,512:300}[trial['cap']]
        def wave(stage,k):
            gate=Barrier(8,timeout=25)
            def generate(key):
                i,mode=key
                args=payload(trial,api.MODEL,i,mode)
                gate.wait()
                start=time.time()
                result=api.request('/v1/completions',args,timeout=timeout)
                api.save(folder/f'{stage}-{mode}-{i}.json',dict(start=start,end=time.time(),
                         wave=k,case=trial['cases'][i]['key'],payload=args,response=result))
                api.require(len(result['choices'])==1,'PAIRED_CHOICES')
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(generate,batch(k)))
            api.require(api.request('/health'),'PAIRED_HEALTH')
            print('PAIR',folder.name,stage,k,'OK',flush=True)
        def check(step,action):
            result=api.control(folder,step,action,name,timeout=75)
            api.require(result.get('effect')==name and result.get('level')=='high'
                and result.get('confirmation')=='all_groups','PAIR_CONTROL')
            return result
        # Protect time for the two full waves and all cleanup operations.
        # A pending item has no activation and is never treated as exercised.
        for k in (0,1):
            api.require(time.monotonic()+timeout+85<deadline,'PAIR_BASELINE_BUDGET')
            wave('baseline',k)
        api.require(deadline-time.monotonic()>2*timeout+5*75+10,
                    'PAIR_ACTIVATION_BUDGET')
        ops=[]
        try:
            ops.append(check('01-on','inject'))
            for k in (0,1):
                api.require(time.monotonic()+timeout+3*75+10<deadline,'PAIR_ACTIVE_BUDGET')
                wave('active',k)
                ops.append(check('0'+str(2+k)+'-wave','query'))
        finally:
            off=check('04-off','clean')
        ops.append(off)
        readback=check('05-readback','query')
        time.sleep(.55)
        removed=api.cycle([*ops,readback],api.audit_lines(),api.GROUPS,api.MODEL)
        api.save(folder/'removed.json',removed)
        for k in (0,1):
            api.require(time.monotonic()+timeout+85<deadline,'PAIR_AFTER_BUDGET')
            wave('after',k)
        final=check('06-confirm','query')
        time.sleep(.55)
        proof=api.cycle([*ops,final],api.audit_lines(),api.GROUPS,api.MODEL)
        api.require(proof==removed and all(w.get('changed',0)>0 for w in
                    proof['counters_per_worker'].values()),'PAIR_PROOF')
        api.save(folder/'cycle.json',proof)
        print('CYCLE',folder.name,proof,flush=True)
