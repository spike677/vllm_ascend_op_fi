"""No-extension comparison on the QSA boundary or short routed-expert workload.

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
ARGS = COMMAND[:-4]+['--api-server-count','1']


def protocol():
    profile=json.loads(Path('/trial/profile.json').read_bytes())
    name=profile.get('protocol')
    require(name in ('qsa-plain','q4-grouped-plain','q4-address-plain') and profile ==
            dict(model='q4', operation='dedicated-visual', api_count=1,
                 protocol=name), 'PLAIN_PROFILE')
    require(COMMAND[-4]=='--worker-extension-cls' and COMMAND[-2]=='--middleware'
            and not set(ARGS) & {'--middleware','--worker-extension-cls'} and
            not any(x.startswith('DCAT_') for x in os.environ) and
            'dcatpfi_service' not in os.environ['VLLM_PLUGINS'] and
            all(importlib.util.find_spec(k) is None for k in ('dcatpfi_tools','fault_injection')),
            'PLAIN_NO_EXTENSION')
    save('shared-memory',attest(os.statvfs('/dev/shm')))
    return dict(protocol=name,argv=ARGS,cycles=CYCLES,worker_extension=False,middleware=False,
                plugin=False,installed=False,injections=0,qualification_granted=False)


def settings(facts):
    name=facts['protocol']
    return name!='qsa-plain', 8 if name=='q4-address-plain' else 4


def payload(label,index,short,length):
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
    args=parser.parse_args(ARGS[1:])
    cli.validate(args)
    args.model=args.model_tag
    cfg=AsyncEngineArgs.from_cli_args(args)
    require(args.api_server_count==1 and cfg.async_scheduling and cfg.enable_prefix_caching
            and cfg.max_num_seqs==8 and cfg.tensor_parallel_size==2 and cfg.enforce_eager
            and not cfg.enable_expert_parallel and not cfg.skip_tokenizer_init and
            not cfg.language_model_only and not args.middleware and not args.worker_extension_cls,
            'PLAIN_CONFIG')
    short,length=settings(facts)
    hashes=[]
    for i in range(7):
        data=payload('body',i,short,length)
        request=ChatCompletionRequest.model_validate_json(data)
        require(request.temperature==0 and request.seed==42 and request.logprobs
                and request.top_logprobs==5 and request.return_token_ids and request.max_tokens==length,
                'PLAIN_BODY')
        hashes.append(hashlib.sha256(data).hexdigest())
    save('precheck',dict(facts,devices_used=False,requests=hashes))


def infer(label,indices,short,length):
    def one(i):
        data=payload(label,i,short,length)
        req=urllib.request.Request(BASE+cases.ENDPOINT,data=data,
                                   headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=300 if label=='warmup' else 140) as res:
            answer=json.load(res)
        tokens,text,reason=cases.choice(answer,length)
        require(answer['choices'][0]['index']==0 and answer['usage']['prompt_tokens']==
                (101 if label=='warmup' or short else cases.BOUNDARY[i]),'PLAIN_PROMPT')
        return dict(input_sha256=hashlib.sha256(data).hexdigest(),index=i,tokens=tokens,text=text,
                    reasoning=reason,response=answer)
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        save(label,list(pool.map(one,indices)))


def run(facts):
    save('starting',facts)
    start=time.monotonic()
    proc=subprocess.Popen(ARGS)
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
        infer('warmup',[6],short,length)
        samples=cases.cases(False) if short else cases.boundary_samples()
        for cycle in range(CYCLES):
            prefix='pair-'+str(cycle)+'-'
            for label,indices in [('base',samples[0]), *[('wave-'+str(j),x)
                                  for j,x in enumerate(samples)], ('after',samples[0])]:
                require(time.monotonic()-start<2940 and proc.poll() is None, 'PLAIN_WINDOW')
                infer(prefix+label,indices,short,length)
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
