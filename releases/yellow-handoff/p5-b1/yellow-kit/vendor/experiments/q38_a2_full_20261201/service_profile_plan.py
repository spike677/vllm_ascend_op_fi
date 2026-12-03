"""Unique stimulus subsets; never borrow a baseline with other requests/settings."""
import hashlib
from tools.effect_raw import canonical
from tools.effect_raw_questions import manifest
from tools.effect_service_session import key


def plans(ex,profile,names):
    result={}
    for name in names:
        q=manifest(True);sampling=dict(temperature=.8 if name=='external.row24_exponential_noise' else 0,
            seed=42,logprobs=5,max_tokens=4)
        visual=profile=='vision_deterministic_64_tokens4'
        if profile=='text_1024_tokens16':
            from tools.effect_communication_runner import questions
            q=questions();sampling['max_tokens']=16
        elif name=='28.fia.query_partition_proxy':
            from tools.effect_long_questions import query_prefill
            q=query_prefill()
        elif name.startswith(('external.row14_','external.row40_')):
            prefix='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. '
            for item in q['questions']:item['prompt']=prefix+item['prompt']
            q['sha256']=hashlib.sha256(canonical(q['questions'])).hexdigest()
        if visual:
            from tools.effect_visual_runner import fixture_images
            from product_http_probe import visual_effect_reply
            images,ids=fixture_images()
            sender=lambda prompts,sampling:visual_effect_reply(ex,prompts,sampling,images,ids)
        else:
            def sender(prompts,sampling):
                import time
                rows=[];timings=[]
                for i,prompt in enumerate(prompts):
                    started=time.monotonic()
                    reply=ex.post('/v1/completions',dict(model='acceptance',prompt=prompt,
                        min_tokens=sampling['max_tokens'],ignore_eos=True,return_token_ids=True,
                        return_tokens_as_token_ids=True,**sampling))
                    if len(reply.get('choices',[]))!=1:raise ValueError('SERVICE_BASELINE_SERIAL_REPLY_REQUIRED')
                    rows.append(dict(reply['choices'][0],index=i))
                    timings.append(dict(index=i,seconds=time.monotonic()-started,includes_queue_time=True,api_request_id=reply.get('id')))
                return dict(choices=rows,request_timings=timings)
        result.setdefault(key(q,sampling),dict(questions=q,sampling=sampling,sender=sender,max_context=1024,
            prompt_sender=None if visual else lambda request:ex.post('/v1/completions',request)))
    return list(result.values())
