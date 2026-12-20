"""No-extension comparison on the QSA, attention or short routed-expert workloads.

A fresh native vLLM process with no dcat install or control calls. The two
flanking observations have the original order and inputs, not cache resets.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import visual_cases as cases
from replica_resources import attest
from visual_discovery import BASE, COMMAND, save


require = cases.require
CYCLES = 14
ATTENTION = 'q4-dp-attention-plain'


def unextended(name):
    source=COMMAND
    if name==ATTENTION:
        from replica_cold import COMMAND as source
    require(source[-4]=='--worker-extension-cls' and source[-2]=='--middleware','PLAIN_TAIL')
    args=source[:-4]+['--api-server-count','1']
    require(not set(args) & {'--middleware','--worker-extension-cls'}
            and args.count('--api-server-count')==1,'PLAIN_EXTENSION')
    return args


def protocol():
    profile=json.loads(Path('/trial/profile.json').read_bytes())
    name=profile.get('protocol')
    require(name in ('qsa-plain','q4-grouped-plain','q4-address-plain',ATTENTION) and profile ==
            dict(model='q4', operation='dedicated-visual', api_count=1,
                 protocol=name), 'PLAIN_PROFILE')
    args=unextended(name)
    require(not any(x.startswith('DCAT_') for x in os.environ) and
            'dcatpfi_service' not in os.environ['VLLM_PLUGINS'] and
            all(importlib.util.find_spec(k) is None for k in ('dcatpfi_tools','fault_injection')),
            'PLAIN_NO_EXTENSION')
    save('shared-memory',attest(os.statvfs('/dev/shm')))
    return dict(protocol=name,argv=args,cycles=4 if name==ATTENTION else CYCLES,worker_extension=False,middleware=False,
                plugin=False,installed=False,injections=0,qualification_granted=False)


def settings(facts):
    name=facts['protocol']
    return name!='qsa-plain', 8 if name=='q4-address-plain' else 4


def payload(label,index,short,length,*,text=False):
    if text:
        return json.dumps(cases.text_request(index,length=length),sort_keys=True).encode()
    image=cases.images()[index]
    body=cases.request(image,length) if label=='warmup' or short else cases.boundary_request(image,index)
    return json.dumps(body,sort_keys=True).encode()


def check(facts):
    require(not list(Path('/dev').glob('davinci*')), 'PLAIN_PREFLIGHT')
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    parser=FlexibleArgumentParser()
    cli=ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args=parser.parse_args(facts['argv'][1:])
    cli.validate(args)
    args.model=args.model_tag
    cfg=AsyncEngineArgs.from_cli_args(args)
    text=facts['protocol']==ATTENTION
    if text:
        require(cfg.data_parallel_size==cfg.data_parallel_size_local==2 and cfg.enable_expert_parallel
                and cfg.tensor_parallel_size==1,'PLAIN_DP_TOPOLOGY')
    else:
        require(cfg.tensor_parallel_size==2 and not cfg.enable_expert_parallel,'PLAIN_TP_TOPOLOGY')
    require(args.api_server_count==1 and cfg.async_scheduling and cfg.enable_prefix_caching
            and cfg.max_num_seqs==8 and cfg.enforce_eager and not cfg.skip_tokenizer_init and
            not cfg.language_model_only and not args.middleware and not args.worker_extension_cls,
            'PLAIN_CONFIG')
    short,length=settings(facts)
    hashes=[]
    for i in range(7):
        data=payload('body',i,short,length,text=text)
        request=ChatCompletionRequest.model_validate_json(data)
        require(request.temperature==0 and request.seed==42 and request.logprobs
                and request.top_logprobs==5 and request.return_token_ids and request.max_tokens==length,
                'PLAIN_BODY')
        hashes.append(hashlib.sha256(data).hexdigest())
    save('precheck',dict(facts,devices_used=False,requests=hashes))


def infer(label,indices,short,length,*,text_mode=False):
    def one(i):
        data=payload(label,i,short,length,text=text_mode)
        req=urllib.request.Request(BASE+cases.ENDPOINT,data=data,
                                   headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=300 if label=='warmup' else 140) as res:
            answer=json.load(res)
        tokens,text,reason=cases.choice(answer,length)
        if text_mode:
            prompt=answer['prompt_token_ids']
            require(isinstance(prompt,list) and all(type(token) is int and token>=0 for token in prompt)
                    and answer['usage']['completion_tokens']==length,'PLAIN_TEXT')
            size=len(prompt)
        else:
            size=101 if label=='warmup' or short else cases.BOUNDARY[i]
        require(answer['choices'][0]['index']==0 and size>0 and answer['usage']['prompt_tokens']==size,
                'PLAIN_PROMPT')
        return dict(input_sha256=hashlib.sha256(data).hexdigest(),index=i,tokens=tokens,text=text,
                    reasoning=reason,response=answer)
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        save(label,list(pool.map(one,indices)))


def sequence(name,cycle,short):
    if name==ATTENTION:
        for phase in range(3):
            for j,items in enumerate(cases.text_waves(None)):
                yield f'plain-{cycle}-{phase}-{j}',items
        return
    samples=cases.cases(False) if short else cases.boundary_samples()
    for label,indices in [('base',samples[0]), *[('wave-'+str(j),x)
                          for j,x in enumerate(samples)], ('after',samples[0])]:
        yield 'pair-'+str(cycle)+'-'+label,indices


def run(facts):
    save('starting',facts)
    start=time.monotonic()
    proc=subprocess.Popen(facts['argv'])
    done=0
    try:
        while time.monotonic()-start<1560:
            require(proc.poll() is None,'PLAIN_EXIT')
            try:
                with urllib.request.urlopen(BASE+'/health',timeout=4) as res:
                    if res.status==200:
                        break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError('PLAIN_STARTUP')
        short,length=settings(facts)
        text=facts['protocol']==ATTENTION
        infer('warmup',[6],short,length,text_mode=text)
        for cycle in range(facts['cycles']):
            for label,indices in sequence(facts['protocol'],cycle,short):
                require(time.monotonic()-start<2940 and proc.poll() is None, 'PLAIN_WINDOW')
                infer(label,indices,short,length,text_mode=text)
            done+=1
        save('completed',dict(facts,completed=done))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(100)
        save('release',dict(exit=proc.returncode,elapsed=time.monotonic()-start,
                            removed=proc.poll() is not None,completed=done))
        require(proc.returncode==0,'PLAIN_RELEASE')


if __name__=='__main__':
    require(sys.argv[1:] in (['--imports'],['--offline']), 'MODE')
    facts=protocol()
    check(facts) if sys.argv[1]=='--imports' else run(facts)
