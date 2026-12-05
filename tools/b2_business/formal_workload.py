"""Exact historical request payloads, with no bootstrap or authority functions."""
def effect_payload(prompts,sampling):
    return dict(sampling,model='acceptance',prompt=prompts,min_tokens=sampling['max_tokens'],
                ignore_eos=True,return_tokens_as_token_ids=True)


def visual_effect_reply(ex,prompts,sampling,images,identities):
    choices=[];replies=[]
    for index,prompt in enumerate(prompts):
        payload=effect_payload(None,sampling);payload.pop('prompt')
        payload.update(return_token_ids=True,messages=[dict(role='user',content=[
            dict(type='image_url',image_url=dict(url=images[1+index%2])),dict(type='text',text=prompt)])])
        if 'logprobs' in sampling:payload.update(logprobs=True,top_logprobs=sampling['logprobs'])
        reply=ex.post('/v1/chat/completions',payload);replies.append(reply)
        if len(reply['choices'])!=1:raise ValueError('VISUAL_SINGLE_CHOICE_REQUIRED')
        choices.append(dict(reply['choices'][0],index=index))
    return dict(choices=choices,raw_api_replies=replies)
