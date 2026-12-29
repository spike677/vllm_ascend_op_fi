"""Lab-only trial. Run pip-installed clients and examine independent engine receipts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import http.client
import json
import os
import re
import signal
import subprocess as sp
import sys
import time

from dcatpfi_tools.effect_distribution import NAMES, require
from dcatpfi_tools.effect_worker import EffectWorker
from dcatpfi_tools.service_install import installed_files
from effect_receipts import cycle as audit_cycle
from effect_questions import QUESTIONS, GLYPHS, glyph_payload
from replica_resources import attest


OUT = Path('/evidence')
PORT, MODEL = 19749, 'acceptance'
GROUPS = ((0,), (1,))
EXT = 'dcatpfi_tools.effect_worker.EffectWorker'
COMMAND = ['vllm','serve','/model','--served-model-name',MODEL,'--host','127.0.0.1',
           '--port',str(PORT),'--tensor-parallel-size','1','--data-parallel-size','2',
           '--data-parallel-size-local','2','--enable-expert-parallel',
           '--distributed-executor-backend','mp','--dtype','bfloat16','--quantization','ascend',
           '--enforce-eager','--enable-prefix-caching','--async-scheduling',
           '--enable-prompt-tokens-details','--max-model-len','8192','--max-num-seqs','8',
           '--max-num-batched-tokens','8192','--seed','42','--limit-mm-per-prompt',
           '{"image":1,"video":0}','--gpu-memory-utilization','0.8','--trust-remote-code',
           '--shutdown-timeout','40','--api-server-count','1','--worker-extension-cls',EXT]
PROMPTS = ['春天的清晨，我推开窗户，看见远处的山坡上',
           '夏夜的星空格外明亮，河边的萤火虫',
           'Write a short paragraph explaining how rainbows form. A rainbow',
           'The train arrived at the quiet seaside village and the first person to step out was']


def save(path, obj):
    with (OUT/path).open('x',encoding='utf8') as file:
        json.dump(obj,file,ensure_ascii=False,sort_keys=True,indent=2)


def check_window():
    require(not (OUT/'window-hold').exists(),'EFFECT_WINDOW_HOLD')


def request(path, payload=None, rank=None, *, timeout=300):
    if payload is not None:
        check_window()
    conn=http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout if payload else 6)
    try:
        if payload:
            headers={'Content-Type':'application/json'}
            if len(GROUPS)>1:
                headers['X-data-parallel-rank']=str(rank)
            conn.request('POST',path,json.dumps(payload),headers)
        else:
            conn.request('GET',path)
        response=conn.getresponse()
        body=response.read()
        require(response.status==200,'HTTP_'+str(response.status)+' '+str(body[:450]))
        return json.loads(body) if body else True
    finally:
        conn.close()


def warmup():
    # CANN's first prefill and first decode perform separate cold compilations.
    # Wait within the original container lifetime. Never count these as baseline samples.
    def cold(i):
        payload=dict(model=MODEL,prompt=PROMPTS[i],max_tokens=6,temperature=0,
                     top_p=1.0,seed=42+i,return_token_ids=True)
        started=time.time()
        result=request('/v1/completions',payload,i%len(GROUPS),timeout=600)
        save('warmup-'+str(i)+'.json',dict(start=started,end=time.time(),requested_dp=i%len(GROUPS),
                                          payload=payload,response=result))
        require(result['usage']['completion_tokens']>0, 'COLD_RESPONSE')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cold,range(len(PROMPTS))))
    require(request('/health'),'COLD_HEALTH')
    print('WARMUP_COMPLETE',flush=True)


def wave(folder, label, mode):
    graded=folder.name.endswith('effect.output_degrade')
    diagnostic=folder.name.endswith('effect.nan')
    prompts=[q[1] for q in QUESTIONS] if graded else PROMPTS

    def generate(i):
        params=dict(model=MODEL,prompt=prompts[i],max_tokens=16 if graded else (6 if diagnostic else 48),temperature=0 if mode=='greedy' else 0.85,
                    top_p=1.0,seed=42+i,return_token_ids=True)
        started=time.time()
        result=request('/v1/completions',params,i%2)
        record=dict(payload=params,requested_dp=i%2,response=result,start=started,end=time.time())
        save(folder/(label+'-'+mode+'-'+str(i)+'.json'),record)
        require(len(result['choices'])==1 and result['usage']['completion_tokens']>0,'EMPTY_RESPONSE')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(prompts),4):
            list(pool.map(generate,range(start,min(start+4,len(prompts)))))
    print(folder.name,label,mode,'OK',flush=True)


def tp_wave(folder,label,mode):
    # A client wave does not imply an actual mixed sampler call.
    count={'one':1,'pair':2,'mixed':8,'long':4}[mode]
    nan=folder.name.endswith('effect.nan')
    def send(i):
        text=QUESTIONS[i][1] if folder.name.endswith('output_degrade') else PROMPTS[i%4]
        temperature=0 if mode=='one' or mode=='mixed' and i%2==0 else 0.85
        params=dict(model=MODEL,prompt=text,max_tokens=6 if nan else 24,
                    temperature=temperature,seed=42+i,top_p=1.,return_token_ids=True)
        if meta.get('glyph_trial'):
            params=glyph_payload(MODEL,mode,i)
        elif mode=='mixed':
            # The stop column was a normal Qwen4 content token in qfx221a.
            params.update(stop_token_ids=[103637],min_tokens=3,ignore_eos=i%4==1)
        start=time.time()
        answer=request('/v1/completions',params)
        save(folder/f'{label}-{mode}-{i}.json',dict(payload=params,response=answer,
                                                  start=start,end=time.time()))
        require(len(answer['choices'])==1 and answer['usage']['completion_tokens']>0,'TP_RESPONSE')
    with ThreadPoolExecutor(max_workers=count) as pool:
        list(pool.map(send,range(count)))
    print(folder.name,label,mode,'OK',flush=True)
    # A separate batch under the same receipts. Keep 15 requests within
    # the independent retained-position review bound (16 requests).
    if (mode=='mixed' and meta.get('glyph_trial')=='paired-zh-v2' and
            folder.name.endswith('-effect.rare_char')):
        check_window()
        tp_wave(folder,label,'long')


def cycle(controls, lines, groups, model):
    return audit_cycle(controls, lines, groups, model, confirm_port=PORT)


def audit_lines():
    raw=(OUT/'server.log').read_text(errors='replace')
    return re.sub(r'\x1b\[[0-9;]*m','',raw).splitlines()


def control(folder, step, action, name, registry=False, *, timeout=175):
    if registry:
        verb={'inject':'enable','query':'status','clean':'disable'}[action]
        args=['dcatpfi-registry',verb,name]
        require(any(line.endswith('= '+' '.join(args)) for line in Path('/trial/effects.cfe').read_text().splitlines()),
                'REGISTRY_COMMAND')
    else:
        args=['dcat',action+' '+name]
    require(0<timeout<=175, "CONTROL_BUDGET")
    if action=='inject':
        check_window()
    proc=sp.run(args,capture_output=True,text=True,timeout=timeout)
    save(folder/(step+'.json'),dict(argv=args,exit=proc.returncode,out=proc.stdout,err=proc.stderr,at=time.time()))
    print(folder.name,step,proc.returncode,proc.stdout[:240],proc.stderr[:120],flush=True)
    obj=json.loads(proc.stdout)
    require((proc.returncode,obj.get('confirmation')) in ((3,'first_group_only'),(0,'all_groups')),
            'CONTROL_'+step)
    return obj


def run_round(name,registry):
    folder=OUT/(('registry-' if registry else 'dcat-')+name)
    folder.mkdir()
    modes=('one','pair','mixed') if len(GROUPS)==1 else ('greedy','random')
    generate=tp_wave if len(GROUPS)==1 else wave
    for mode in modes:
        generate(folder,'baseline',mode)
    controls=[]
    check_window()
    try:
        activation=control(folder,'01-on','inject',name,registry)
        controls.append(activation)
        for step,mode in enumerate(modes,2):
            generate(folder,'active',mode)
            controls.append(control(folder,'0'+str(step)+'-'+mode,'query',name,registry))
    finally:
        stopped=control(folder,'04-off','clean',name,registry)
        controls.append(stopped)
    readback=control(folder,'05-readback','query',name,registry)
    time.sleep(0.6)
    result=cycle([*controls,readback],audit_lines(),GROUPS,MODEL)
    save(folder/'removed.json',result)
    for mode in modes:
        generate(folder,'after',mode)
    after=control(folder,'06-confirm','query',name,registry)
    time.sleep(0.4)
    proof=cycle([*controls,after],audit_lines(),GROUPS,MODEL)
    changes=[c.get('changed',0) for c in proof['counters_per_worker'].values()]
    require(any(changes) if len(GROUPS)==1 else all(changes),'NO_EFFECT_CHANGE')
    if meta.get('native_draft'):
        counters=proof['counters_per_worker']
        observed=[r for r in controls[-2]['workers'] if r['counters'].get('verify_requests')]
        require(observed and all(r['sampling']['draft_steps']==meta['native_draft']['num_speculative_tokens']
                and r['sampling']['target']=='apply_sampling_params'
                and r['sampling']['verification']=='observed' for r in observed),'NO_TARGET_VERIFY')
        require(any(v.get('verified_prefix_changed') for v in counters.values()),'NO_VERIFIED_CHANGE')
    save(folder/'cycle.json',proof)
    print('CYCLE',folder.name,proof,flush=True)


def glyph_table():
    """Offline preflight in the image. Cross-check against the real Worker pool later."""
    from vllm.tokenizers.registry import get_tokenizer
    from dcatpfi_tools.effect_distribution import Distribution
    import hashlib
    # Exercise the same tokenizer loader used in the reviewed native launch.
    # The mounted model is read-only and this container has no network.
    t=get_tokenizer('/model',trust_remote_code=True)
    sources={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('/model').iterdir()
             if f.is_file() and (f.name.startswith(('tokeniz','encoding_')) or f.suffix=='.model')}
    require(sources,'TOKENIZER_SOURCES')
    pools={}
    for name in GLYPHS:
        algo=Distribution('MRv2',name,'high',t,max(t.get_vocab().values())+1,())
        entries=sorted([list(key) if isinstance(key,tuple) else [key],ch] for key,ch in algo.rare.items())
        pools[name]=dict(summary=algo.pool,entries=entries)
        print('Pool',name,algo.pool,flush=True)
    if meta['glyph_trial']=='paired-zh-v2':
        require(algo.channels.piece is not None,'GLYPH_BYTE_READER')
    save('glyph-table.json',dict(tokenizer=sources,pools=pools))


def delivered_bytes():
    """Only public completion IDs, offline after the service has stopped."""
    from vllm.tokenizers.registry import get_tokenizer
    from dcatpfi_tools.effect_channels import Channels
    t=get_tokenizer('/model',trust_remote_code=True)
    piece=Channels(t,False).piece
    ids=set()
    for stage in ('baseline','active','after'):
        for path in OUT.glob('*-effect.*/'+stage+'-*.json'):
            choice,=json.loads(path.read_bytes())['response']['choices']
            ids.update(choice['token_ids'])
    require(ids and piece is not None,'GLYPH_BYTE_READER')
    save('response-bytes.json',dict(table={str(i):piece(i).hex() for i in sorted(ids)}))


def precheck():
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.completion.protocol import CompletionRequest
    require(not list(Path('/dev').glob('davinci*')), 'DEVICE_IN_CHECK')
    parser=FlexibleArgumentParser()
    cli=ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args=parser.parse_args(COMMAND[1:])
    cli.validate(args)
    args.model=args.model_tag
    cfg=AsyncEngineArgs.from_cli_args(args)
    require(cfg.enable_expert_parallel==(len(GROUPS)>1) and cfg.enforce_eager and cfg.enable_prefix_caching
            and cfg.async_scheduling and cfg.tensor_parallel_size==len(GROUPS[0]) and args.api_server_count==1
            and cfg.data_parallel_size==len(GROUPS)
            and (cfg.data_parallel_size_local==len(GROUPS) or
                 (len(GROUPS)==1 and cfg.data_parallel_size_local is None))
            and cfg.worker_extension_cls==EXT and not args.middleware and cfg.model=='/model'
            and args.host=='127.0.0.1' and args.port==PORT,'CONFIG')
    if meta.get('native_draft'):
        require(cfg.speculative_config==meta['native_draft'],'SPEC_CONFIG')
    probe=CompletionRequest(model=MODEL,prompt=PROMPTS[0],max_tokens=48,seed=42,temperature=0,
                            top_p=1.0,return_token_ids=True)
    require(probe.return_token_ids, 'TOKEN_IDS')
    if meta.get('glyph_trial'):
        for mode,n in (('one',1),('pair',2),('mixed',8),('long',4)):
            for i in range(n):
                require(CompletionRequest(**glyph_payload(MODEL,mode,i)).return_token_ids,'GLYPH_PAYLOAD')
        glyph_table()
    elif 'temperature_pairs' in meta:
        from effect_temperature import validate
        validate(sys.modules[__name__],CompletionRequest)
    elif meta['scope']==['effect.output_degrade']:
        from effect_long import local_plan,payload,MODES
        spec=local_plan()
        for mode in MODES:
            for i in range(len(spec['prompts'])):
                p=CompletionRequest(**payload(spec,MODEL,mode,i))
                require(p.return_token_ids and p.max_tokens in (64,512),'LONG_PAYLOAD')
        save('matrix.json',spec)
    save('precheck.json',dict(qualification_granted=False,argv=COMMAND,devices=False))


def live():
    trial_started=time.monotonic()
    active=tuple(meta['scope'])
    require(active in (GLYPHS,NAMES,('effect.rare_char',),('effect.nan',),('effect.output_degrade',)),'SCOPE')
    save('launch.json',dict(argv=COMMAND,scope=active,shm=attest(os.statvfs('/dev/shm')),started=time.time()))
    with (OUT/'server.log').open('xb') as log:
        check_window()
        proc=sp.Popen(COMMAND,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            print('SERVER_PID',proc.pid,flush=True)
            deadline=time.monotonic()+1050
            while time.monotonic()<deadline:
                check_window()
                require(proc.poll() is None,'SERVICE_EXIT')
                try:
                    if request('/health'):
                        break
                except (OSError,http.client.HTTPException,ValueError):
                    pass
                time.sleep(3)
            else:
                raise TimeoutError('STARTUP')
            check_window()
            save('models.json',request('/v1/models'))
            idle=control(OUT,'00-idle','query',active[0])
            require(idle['phase']=='idle','NOT_IDLE')
            print('READY',flush=True)
            check_window()
            warmup()
            if 'temperature_pairs' in meta:
                from effect_temperature import paired, VERSION
                require(meta['temperature_pairs']==VERSION and active==NAMES and GROUPS==((0,1),),
                        'PAIRED_LAYOUT')
                paired(sys.modules[__name__],trial_started+3070)
                require(request('/health'),'UNHEALTHY')
            elif active==('effect.output_degrade',):
                from effect_long import paired
                paired(sys.modules[__name__],trial_started+3070)
            else:
                for registry in (False,True):
                    for name in active:
                        run_round(name,registry)
                        require(request('/health'),'UNHEALTHY')
            save('completed.json',dict(qualification_granted=False,healthy=True,at=time.time()))
        except Exception as exc:
            save('failure.json',dict(at=time.time(),kind=type(exc).__name__,reason=str(exc)[:450]))
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
            rc=proc.wait(timeout=125)
            save('shutdown.json',dict(pid=proc.pid,exit=rc,at=time.time()))
            require(rc in (0,-signal.SIGTERM),'SHUTDOWN')
        if meta.get('glyph_trial')=='paired-zh-v2':
            delivered_bytes()


if __name__=='__main__':
    meta=json.loads(Path('/trial/manifest.json').read_bytes())
    if meta.get('lab_layout')=='tp2':
        require(meta['scope'] in (list(GLYPHS),list(NAMES),['effect.nan']),'TP_SCOPE')
        require((meta['scope']==list(GLYPHS))==(meta.get('glyph_trial') in ('paired-zh-v1','paired-zh-v2')) and
                (not meta.get('glyph_trial') or meta.get('native_draft')),'GLYPH_SCOPE')
        GROUPS=((0,1),)
        start=COMMAND.index('--tensor-parallel-size')
        COMMAND[start:COMMAND.index('--distributed-executor-backend')]=['--tensor-parallel-size','2']
    if 'native_draft' in meta:
        require(GROUPS==((0,1),) and meta['scope'] in (list(NAMES),list(GLYPHS)) and
                meta['native_draft']=={'method':'mtp','num_speculative_tokens':1},'SPEC_TRIAL')
        COMMAND.extend(['--speculative-config',json.dumps(meta['native_draft'],separators=(',',':'))])
    installed=installed_files()
    require(installed['sha256']==meta['install_content_sha256']
            and callable(EffectWorker.dcat_effect),'INSTALL')
    config=Path.home()/'.config/dcat/accuracy_injection_effects.json'
    config.parent.mkdir(parents=True,exist_ok=True)
    save(config,dict(default=dict(model=MODEL,port=PORT)))
    listing=sp.check_output(['dcat','list','--effects'],text=True,timeout=40)
    save('identity.json',dict(installed=installed,listing=json.loads(listing),config=json.loads(config.read_text()),
                              network=os.listdir('/sys/class/net'),dev=os.getenv('VLLM_SERVER_DEV_MODE'),
                              native_nan=os.getenv('VLLM_COMPUTE_NANS_IN_LOGITS'),
                              raises=os.getenv('VLLM_RAISE_ON_LOGIT_NANS')))
    if sys.argv[1]=='--imports':
        precheck()
    else:
        require(sys.argv[1]=='--offline','MODE')
        live()
