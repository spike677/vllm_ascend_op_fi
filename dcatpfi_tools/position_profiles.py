"""Local read-only prompts. Profile selection does not assert that the path executed."""
import base64
import hashlib
from pathlib import Path


def request(profile,model,*,max_seqs,context,image=None,image_limit=0,block=128,ratio=128):
    if not model or min(context,max_seqs,block,ratio)<1:
        raise ValueError('PROFILE_CONFIG')
    common=dict(model=model,temperature=0,seed=42,max_tokens=4,ignore_eos=True)
    route='/v1/completions'
    expected=1
    proof={}
    if profile=='vision':
        if image_limit<1 or image is None:raise ValueError('IMAGE_NOT_ENABLED')
        data=Path(image).read_bytes()
        if data.startswith(b'\x89PNG\r\n\x1a\n'):mime='image/png'
        elif data.startswith(b'\xff\xd8\xff'):mime='image/jpeg'
        else:raise ValueError('PNG_OR_JPEG_REQUIRED')
        proof['image_sha256']=hashlib.sha256(data).hexdigest()
        route='/v1/chat/completions'
        uri='data:'+mime+';base64,'+base64.b64encode(data).decode()
        body=dict(common,messages=[dict(role='user',content=[
             dict(type='image_url',image_url=dict(url=uri)),
             dict(type='text',text='Describe the image in a few words.')])])
    else:
        tokens={'text':64,'random':64,'batch':64,'before':max(block-1,1),'edge':block,
                'p4095':4095,'p4096':4096,'p4097':4097,'cross':block+1,'long':max(1184,2*block+1,2*ratio+1)}
        if profile not in tokens:raise ValueError('UNKNOWN_PROFILE')
        n=tokens[profile]
        if context<n+4:raise ValueError('INSUFFICIENT_CONTEXT')
        prompt=[100+i%89 for i in range(n)]
        if profile=='random':common['temperature']=1
        if profile=='batch':
            if max_seqs<2:raise ValueError('DEPLOYMENT_MAX_SEQS')
            expected=2
            prompt=[prompt,prompt[::-1]]
        body=dict(common,prompt=prompt,logprobs=5)
        proof.update(prompt_tokens=n,block=block,ratio=ratio)
    return dict(profile=profile,route=route,expected=expected,body=body,inputs=proof)


def ordered(response,expected):
    choices=sorted(response['choices'],key=lambda x:x['index'])
    if [x['index'] for x in choices]!=list(range(expected)):
        raise ValueError('CHOICE_SET')
    return choices


def compare(base,repeat,observed,after):
    return dict(repeat=base==repeat,observed=base==observed,after=base==after,
                verdict=('UNSTABLE_BASELINE' if base!=repeat else
                         'OBSERVATION_DRIFT' if observed!=base else
                         'RESTORATION_DRIFT' if after!=base else 'EXACT'))
