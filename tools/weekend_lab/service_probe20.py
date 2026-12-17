"""Validate an isolated installed service via the actual dcat binary and vLLM API."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import urllib.parse
import urllib.request

OUT = Path('/evidence')
BASE = os.environ['DCAT_TEST_URL']
PORT = str(urllib.parse.urlsplit(BASE).port)
SAMPLE = json.loads(Path('/trial/prompts.json').read_bytes())
B8 = 'quant.batch_scale_crowding'
GAIN = 'quant.scale_overestimate'
ARGS = ['--model', '/model', '--served-model-name', 'acceptance', '--host', '127.0.0.1', '--port', PORT,
        '--tensor-parallel-size', '2', '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16',
        '--quantization', 'ascend', '--enforce-eager', '--enable-prefix-caching', '--async-scheduling',
        '--enable-prompt-tokens-details', '--max-model-len', '8192', '--max-num-seqs', '8',
        '--max-num-batched-tokens', '8192', '--seed', '42', '--language-model-only',
        '--limit-mm-per-prompt', '{"image":0,"video":0}', '--gpu-memory-utilization', '0.8',
        '--trust-remote-code', '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


V41 = os.environ['DCAT_SERVICE_PROFILE'] == 'v41-tp2-ep2'
if V41:
    ARGS = ['--model', '/model', '--served-model-name', 'micro41', '--host', '127.0.0.1', '--port', PORT,
            '--tensor-parallel-size', '2', '--enable-expert-parallel', '--distributed-executor-backend', 'mp',
            '--dtype', 'bfloat16', '--load-format', 'dummy', '--skip-tokenizer-init', '--quantization', 'ascend',
            '--language-model-only', '--enforce-eager', '--no-enable-prefix-caching', '--no-async-scheduling',
            '--block-size', '128', '--max-model-len', '2048', '--max-num-seqs', '1',
            '--max-num-batched-tokens', '2048', '--gpu-memory-utilization', '0.64', '--seed', '42',
            '--worker-extension-cls', 'fault_injection.b3.service_worker.ServiceExtension']


ARGS = [ARGS[1], *ARGS[2:], '--middleware', 'dcatpfi_tools.service_native.Middleware']
OPERATION=json.loads(Path('/trial/profile.json').read_bytes()).get('operation')
SURVEY=Path('/trial/projection_survey.py').is_file()
ATTENTION_TRACE=Path('/trial/attention_survey.py').is_file()
INDEX_TRACE=Path('/trial/index-protocol.json').is_file()
PLAIN=OPERATION in ('plain','multi-plain')
ROLES=OPERATION in ('roles','roles-measure','roles-long','roles-long-measure','roles-load','roles-long-load')
LONG_CONTROL=Path('/trial/long-control.json').is_file()
if LONG_CONTROL and (not V41 or OPERATION!='multi-plain'):
    raise ValueError('LONG_PLAIN_PROFILE')
LONG_MICRO=OPERATION in ('roles-long','roles-long-measure','roles-long-load') or LONG_CONTROL
MULTI=(ROLES and V41) or OPERATION in ('multi','multi-measure','multi-plain','multi-load')
MEASURE=OPERATION in ('multi-measure','roles-measure','roles-long-measure')
SCOPED=ROLES or OPERATION in ('admission','admission-load','multi','multi-measure','multi-load')
if MULTI:
    if not V41 or ARGS[ARGS.index('--max-num-seqs')+1]!='1':
        raise ValueError('MICRO_ONLY')
    # Separate blue sample. The original single-sequence deployment remains unchanged.
    ARGS[ARGS.index('--max-num-seqs')+1]='8'
    if LONG_MICRO:
        for option in ('--max-model-len','--max-num-batched-tokens'):
            ARGS[ARGS.index(option)+1]='8192'
    SAMPLE={'prompt':[list(range(30+10*i,94+10*i-i%3)) for i in range(8)]}
DELTA=['--worker-extension-cls','fault_injection.b3.service_worker.ServiceExtension',
       '--middleware','dcatpfi_tools.service_native.Middleware']
if ARGS[-len(DELTA):]!=DELTA:
    raise ValueError('UNEXPECTED_LAUNCH_DIFF')
if PLAIN:
    ARGS=ARGS[:-len(DELTA)]
LAUNCH = ['vllm', 'serve', *ARGS]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(label, result):
    with (OUT/(label+'.json')).open('x') as w:
        json.dump(result, w, indent=2, sort_keys=True, ensure_ascii=False)
    print(label, flush=True)


def command(label, text, expected=0):
    argv = text if isinstance(text, list) else ['dcat', text]
    p = sp.run(argv, text=True, capture_output=True, timeout=220)
    save(label+'-command',dict(argv=argv,exit=p.returncode))
    (OUT/(label+'.log')).write_text(p.stdout+p.stderr)
    check(p.returncode == expected, label+' EXIT '+str(p.returncode)+' '+p.stdout[:170]+p.stderr[-160:])
    location, = [s[10:] for s in p.stdout.splitlines() if s.startswith('JSON_FILE=')]
    item = json.loads(Path(location).read_bytes())
    save(label, item)
    check(item['exit_code'] == expected, label)
    return item


def request_json(path, body):
    return urllib.request.Request(BASE+path, data=json.dumps(body).encode('utf-8'),
                                  headers={'Content-Type': 'application/json'}, method='POST')


# qn29: softmax(+Inf) generates a non-JSON probability. Keep the HTTP 400 as
# an effect. Use token IDs for all three phases of the output proxy.
# Q4 captures logits separately. V4.1 adds distinct scored OFF controls.
RANGE_CONTROL = Path('/trial/range_plain.py').is_file() and PLAIN
TOKEN_ONLY_OUTPUT = RANGE_CONTROL
if ROLES:
    from service_trial21 import OUTPUT_BUILDS, RANGE_BUILDS, RANGE_NAME, OUTPUT_NAME
    trial_wheel = json.loads(Path('/trial/build.json').read_bytes())['sha256']
    TOKEN_ONLY_OUTPUT = trial_wheel in (*OUTPUT_BUILDS,*RANGE_BUILDS)
    TOKEN_ONLY_NAME = RANGE_NAME if trial_wheel in RANGE_BUILDS else OUTPUT_NAME


SEPARATE_OFF_SCORES=V41 and OPERATION=='roles-measure' and TOKEN_ONLY_OUTPUT


def completion(prompts, n, *, off_scores=False):
    body = dict(model='acceptance', prompt=prompts, temperature=0, seed=42, max_tokens=n,
                logprobs=5, return_token_ids=True, ignore_eos=True)
    if V41:
        body.update(model='micro41', prompt=prompts[0] if len(prompts)==1 else prompts)
        if MEASURE and (not SEPARATE_OFF_SCORES or off_scores):
            # Ask for the sampled token's score even when skip_tokenizer_init is set.
            # Never substitute a top candidate for a missing reference score.
            body.update(logprobs=1, return_tokens_as_token_ids=True)
        else:
            body.pop('logprobs')
    elif TOKEN_ONLY_OUTPUT:
        body.pop('logprobs')
    return body


SEEDED_CONTROL=Path('/trial/sampling_plain.py').is_file()
RANDOM_TRIAL = False
if ROLES or SEEDED_CONTROL:
    from service_trial21 import SAMPLING_WHEEL
    RANDOM_TRIAL = json.loads(Path('/trial/build.json').read_bytes())['sha256'] == SAMPLING_WHEEL


def trial_request(prompts, n, sampling):
    body = completion(prompts, n)
    if sampling:
        check(RANDOM_TRIAL,'RANDOM_TRIAL_SCOPE')
        body['temperature'] = 0.8
    return body


def infer(label, prompts, n=4, *, control_salt=None, sampling=False):
    if SEPARATE_OFF_SCORES and label in ('score-base','score-restored'):
        check(not sampling and control_salt is None,'OFF_SCORE_SCOPE')
        body=completion(prompts,n,off_scores=True)
    else:
        body=trial_request(prompts,n,sampling)
    check(not sampling or control_salt is None,'RANDOM_CACHE_SALT')
    if control_salt is not None:
        check(not V41 and ((PLAIN and Path('/trial/role-control.json').is_file()) or
                           (ATTENTION_TRACE and MEASURE and label.startswith('survey-'))),'CONTROL_SALT')
        body['cache_salt']=control_salt
    t = time.monotonic()
    try:
        with urllib.request.urlopen(request_json('/v1/completions', body), timeout=600 if label in ('warm-up', 'base') else 180) as reply:
            raw = reply.read()
    except urllib.error.HTTPError as exc:
        (OUT/(label+'-http.txt')).write_bytes(exc.read())
        raise
    (OUT/(label+'.raw')).write_bytes(raw)
    answer = json.loads(raw)
    ordered = sorted(answer['choices'], key=lambda x: x['index'])
    check([x['index'] for x in ordered] == list(range(len(prompts))), label+' INDEX')
    cached = (answer['usage'].get('prompt_tokens_details') or {}).get('cached_tokens')
    result = dict(tokens=[c.get('token_ids') or c['logprobs']['tokens'] for c in ordered],
                  cached=cached, duration=time.monotonic()-t, started=t, ended=time.monotonic(),
                  text=[c['text'] for c in ordered], prompts=prompts)
    if V41 and MEASURE:
        # Keep the wire response unchanged, including null or non-finite scores.
        # Presence alone says nothing about the reference token after divergence.
        result['score_request'] = dict(logprobs=body.get('logprobs'),
            token_ids=body.get('return_tokens_as_token_ids',False),
            returned=[len((c.get('logprobs') or {}).get('token_logprobs') or []) for c in ordered])
    if control_salt is not None:
        result['cache_salt']=control_salt
    if RANDOM_TRIAL:
        result['sampling']={k:body[k] for k in ('temperature','seed','ignore_eos')}
    save(label, result)
    check(all(len(row) == n for row in result['tokens']), label+' TOKENS')
    return result


def status():
    from dcatpfi_tools.service_socket import call
    return call('status', {})


def chat_check():
    if V41:
        save('chat',dict(applicable=False,reason='tokenizer disabled in V4.1 micro'))
        return
    body=dict(model='acceptance',messages=[dict(role='user',content='Name one primary color.')],
              temperature=0,max_tokens=8,stream=False)
    with urllib.request.urlopen(request_json('/v1/chat/completions',body),timeout=180) as reply:
        out=json.loads(reply.read())
    check(len(out['choices'])==1 and out['choices'][0]['message']['role']=='assistant'
          and out['usage']['completion_tokens']>0, 'CHAT')
    save('chat',out)


def stream_checks():
    payload = completion([list(range(30,94))] if V41 else SAMPLE['prompt'][:1], 8)
    payload.pop('logprobs', None)
    payload['stream'] = True
    for cancel in (False, True):
        frames = []
        with urllib.request.urlopen(request_json('/v1/completions',payload), timeout=180) as reply:
            for line in reply:
                if not line.startswith(b'data:'):
                    continue
                content=line[5:].strip()
                if content==b'[DONE]':
                    frames.append('DONE')
                    break
                event=json.loads(content)
                check(bool(event.get('choices')), 'STREAM_FRAME')
                frames.append(event)
                if cancel:
                    break
        check(bool(frames) and (frames[-1]!='DONE' if cancel else frames[-1]=='DONE'), 'STREAM')
        if PLAIN:
            save('cancel' if cancel else 'stream',dict(frames=frames,inflight=None))
            continue
        deadline=time.monotonic()+60
        while True:
            post=status()
            if post['inflight']==0:
                break
            check(time.monotonic()<deadline,'CANCEL_PENDING')
            time.sleep(.2)
        check(post['active_key'] is None and all(r['value']['report']['idle'] for r in post['ranks']), 'STREAM_OFF')
        save('cancel' if cancel else 'stream', dict(frames=frames, inflight=post['inflight']))


def installed_public():
    from dcatpfi_tools import b3_public_names
    from fault_injection.b3.service_catalogue import CONTRACTS
    if 'b3.row13.router_round' in CONTRACTS:
        return b3_public_names.service_public_names()
    return b3_public_names.PUBLIC


def cfe_catalogue():
    import configparser
    PUBLIC=installed_public()
    from dcatpfi_tools.records import section
    from fault_injection.b3.service_catalogue import CONTRACTS
    path = OUT/'candidate.cfe'
    result = sp.run(['dcatpfi-registry', 'export-cfe', '--output', str(path)], check=True, capture_output=True)
    assert json.loads(result.stdout)['recipes'] == len(CONTRACTS)
    config = configparser.ConfigParser(interpolation=None, strict=True)
    config.read(path, encoding='utf8')
    routes = {}
    for public, meta in PUBLIC.items():
        internal = meta['internal_name']
        if internal not in CONTRACTS:
            continue
        sec = config[section(public)]
        check(sec['mechanism'] == public and set(sec)=={'+','?','-','mechanism'}, 'CFE_BINDING')
        routes[public] = {}
        for opcode,verb in (('+','enable'),('?','status'),('-','disable')):
            check(sec[opcode].split() == ['dcatpfi-registry',verb,'#mechanism#'], 'CFE_TEMPLATE')
            routes[public][verb] = ['dcatpfi-registry',verb,sec['mechanism']]
    check(len(config.sections()) == len(routes) == len(CONTRACTS), 'CFE_COUNT')
    return routes


def launch():
    if sys.argv[1] == '--imports':
        if Path('/trial/control-sequence.json').is_file():
            import sequence_control22
            from service_trial21 import QSA_WHEEL
            check(not V41 and OPERATION in ('plain','admission') and
                  json.loads(Path('/trial/build.json').read_bytes())['sha256']==QSA_WHEEL,'CONTROL_PROFILE')
            sequence_control22.verify(json.loads(Path('/trial/control-sequence.json').read_bytes()),SAMPLE['prompt'])
        if PLAIN:
            import importlib.util as util
            from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
            from vllm.engine.arg_utils import AsyncEngineArgs
            parser=FlexibleArgumentParser()
            cli=ServeSubcommand()
            cli.subparser_init(parser.add_subparsers())
            args=parser.parse_args(LAUNCH[1:])
            cli.validate(args)
            args.model=args.model_tag
            parsed=AsyncEngineArgs.from_cli_args(args)
            check(not args.middleware and not getattr(args,'worker_extension_cls',None)
                  and parsed.enforce_eager and parsed.model=='/model'
                  and all(util.find_spec(m) is None for m in ('fault_injection','dcatpfi_tools'))
                  and not any(os.environ.get(k) for k in ('DCAT_SERVICE_ENABLED','DCAT_SERVICE_SOCKET',
                                                         'DCAT_SERVICE_MEASURE')),'PLAIN_SERVICE')
            if RANGE_CONTROL:
                import range_plain
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                range_plain.validate(sys.modules[__name__],CompletionRequest,parsed)
            if SEEDED_CONTROL:
                import sampling_plain
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                sampling_plain.validate(sys.modules[__name__], CompletionRequest)
            if LONG_CONTROL:
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                from service_trial21 import ROLE_WHEEL, text_waves
                cfg=json.loads(Path('/trial/long-control.json').read_bytes())
                check(cfg==dict(waves=text_waves()) and parsed.max_model_len==parsed.max_num_batched_tokens==8192
                      and parsed.max_num_seqs==8 and not parsed.enable_prefix_caching and not parsed.async_scheduling
                      and json.loads(Path('/trial/build.json').read_bytes())['sha256']==ROLE_WHEEL,
                      'LONG_PLAIN_SCOPE')
                for batch in cfg['waves']:
                    req=CompletionRequest.model_validate(completion(batch,4))
                    check(req.prompt==(batch[0] if len(batch)==1 else batch)
                          and sum(map(len,batch))<=parsed.max_num_batched_tokens,'LONG_PLAIN_REQUEST')
            if Path('/trial/role-control.json').is_file():
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                from service_trial21 import ROLE_WHEEL, text_waves
                cfg=json.loads(Path('/trial/role-control.json').read_bytes())
                check(not V41 and parsed.enable_prefix_caching and parsed.async_scheduling
                      and parsed.max_num_seqs==8 and cfg==dict(pairs=6,waves=text_waves())
                      and json.loads(Path('/trial/build.json').read_bytes())['sha256']==ROLE_WHEEL,
                      'ROLE_CONTROL')
                for batch in cfg['waves']:
                    req=CompletionRequest.model_validate(dict(completion(batch,4),cache_salt='pair-00-work'))
                    check(req.prompt==batch and req.cache_salt=='pair-00-work' and
                          sum(map(len,batch))<=parsed.max_num_batched_tokens,'LONG_CONTROL_REQUEST')
            save('precheck',dict(plain=True,argv=LAUNCH,delta=DELTA,plugin=False,devices_used=False,
                                 qualification_granted=False))
            return
        from dcatpfi_tools.service_native import Middleware, validate, plugin_ready
        from dcatpfi_tools.service_control import software
        from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
        from vllm.entrypoints.launchers.app import build_app
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.plugins import load_general_plugins
        from vllm.v1.engine.core import EngineCoreProc
        from acl.rt import memcpy
        import acl
        cann=str(Path(acl.__file__).resolve())
        check(callable(memcpy) and cann.startswith('/usr/local/Ascend/'), 'CANN_ACL')
        check(shutil.which('vllm') and all(p.startswith('/usr/local/Ascend/') for p in
              os.environ.get('PYTHONPATH','').split(':')) and
              os.environ.get('DCAT_SERVICE_MEASURE')==('isolated' if MEASURE else None), 'PURE_INSTALL')
        cli = ServeSubcommand()
        parser = FlexibleArgumentParser()
        cli.subparser_init(parser.add_subparsers())
        args = parser.parse_args(LAUNCH[1:])
        cli.validate(args)
        args.model = args.model_tag
        load_general_plugins()
        check(plugin_ready() and hasattr(EngineCoreProc,'dcat_service_boundary'), 'ENGINE')
        validate(args)
        for key, bad in [('middleware', args.middleware*2), ('worker_extension_cls','test.other'),
                         ('api_server_count',2),('enforce_eager',False)]:
            old=getattr(args,key)
            setattr(args,key,bad)
            try:
                validate(args)
            except RuntimeError:
                pass
            else:
                raise ValueError('NEGATIVE:'+key)
            finally:
                setattr(args,key,old)
        app = build_app(args, ('generate',), None)
        middleware = [m.cls for m in app.user_middleware]
        check(middleware.count(Middleware)==1 and len(middleware)>1 and
              not any(getattr(r, 'path', '')=='/b3/control' for r in app.routes), 'MIDDLEWARE_OR_ROUTE')
        from starlette.routing import Match
        for path in ('/v1/completions',):
            scope = dict(type='http', path=path, method='POST', root_path='', app=app)
            request = request_json(path, dict(model='acceptance'))
            check(request.get_header('Content-type') == 'application/json' and
                  request.get_method() == 'POST' and json.loads(request.data)['model'] == 'acceptance',
                  'REQUEST_JSON')
            check(any(r.matches(scope)[0] == Match.FULL for r in app.routes), 'API_ROUTE:'+path)
        parsed = AsyncEngineArgs.from_cli_args(args)
        check(parsed.model == '/model' and parsed.enforce_eager and parsed.max_num_seqs == (1 if V41 and not MULTI else 8)
              and parsed.async_scheduling == (not V41) and parsed.enable_prefix_caching == (not V41), 'API_ARGS')
        check(shutil.which('dcat'), 'DCAT')
        sp.run(['dcat', '--help'], check=True)
        check(shutil.which('dcatpfi-service') and shutil.which('dcatpfi-registry'),'ENTRY')
        cfe_catalogue()
        import service_executor20
        if OPERATION in ('load','admission-load','multi-load','roles-load','roles-long-load'):
            import service_load20
            check((OPERATION in ('roles-load','roles-long-load') or V41==(OPERATION=='multi-load')) and len(SAMPLE['prompt'])==8 and
                  all(isinstance(p,list if V41 else str) and p for p in SAMPLE['prompt']),'LOAD_INPUT')
            if V41:
                from vllm.entrypoints.openai.completion.protocol import CompletionRequest
                for batch,n in service_load20.micro_cases():
                    body=CompletionRequest.model_validate(completion(batch,n))
                    check(body.return_token_ids and body.prompt==(batch[0] if len(batch)==1 else batch)
                          and body.max_tokens==n and all(len(p)+n<=parsed.max_model_len for p in batch),
                          'MICRO_REQUEST')
        import service_window_controller
        parsed_model=None
        if SCOPED:
            from tp8_preflight21 import parsed_config
            parsed_model=parsed_config(V41)
            import service_trial21 as scoped
            from fault_injection.b3.service_catalogue import CONTRACTS
            build=json.loads(Path('/trial/build.json').read_bytes())
            scope=scoped.reviewed_scope(build,json.loads(Path('/trial/profile.json').read_bytes()))
            check(set(CONTRACTS)==scoped.catalogue(build) and scope<=set(CONTRACTS) and not scoped.PERMIT.exists() and
                  os.environ.get('DCAT_SERVICE_TRIAL_FILE')==str(scoped.PERMIT) and
                  scoped.digest((Path('/trial')/build['wheel']).read_bytes())==build['sha256'],'ISOLATED_ADMISSION')
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        check(INDEX_TRACE==(build['sha256']==scoped.INDEX_WHEEL),'INDEX_WHEEL')
        check(SURVEY==(build['sha256'] in scoped.SURVEY_BUILDS), 'SURVEY_WHEEL')
        check(ATTENTION_TRACE==(build['sha256'] in scoped.ATTENTION_BUILDS), 'ATTENTION_ARTIFACT')
        if ATTENTION_TRACE:
            from fault_injection.b3.service_attention_survey import AttentionSurvey
            from attention_survey import run, cases
            check(not scope and not SURVEY and not INDEX_TRACE and MEASURE and
                  os.environ.get('DCAT_SERVICE_PROJECTION_SURVEY')=='attention' and
                  OPERATION==scoped.ATTENTION_RUNS['v41' if V41 else 'q4'], 'ATTENTION_UNARMED')
            for batch,salt in cases(V41):
                body=completion(batch,3)
                if salt:
                    body['cache_salt']=salt
                request=CompletionRequest.model_validate(body)
                check(request.prompt==(batch[0] if V41 else batch) and request.max_tokens==3 and
                      len(batch[0])+3<=parsed.max_model_len and
                      len(batch[0])<=parsed.max_num_batched_tokens and
                      getattr(request,'cache_salt',None)==salt, 'ATTENTION_PROMPTS')
        if SURVEY:
            from fault_injection.b3.service_projection_survey import ProjectionSurvey
            from projection_survey import run
            check(not scope and os.environ.get('DCAT_SERVICE_PROJECTION_SURVEY')=='isolated'
                  and MEASURE and OPERATION=='roles-measure', 'SURVEY_ONLY')
        if INDEX_TRACE:
            from fault_injection.b3.service_index_measure import IndexTrace
            from index_run52 import verify_plan, only_shared, series_batches, answer_length
            plan=json.loads(Path('/trial/index-protocol.json').read_bytes())
            paired=only_shared(plan)
            verify_plan(plan,build,
                        model='v41' if V41 else 'q4',operation=OPERATION,
                        flag=os.environ.get('DCAT_SERVICE_INDEX_TRACE'))
            for shared in ((True,) if paired else (True,False)):
                for i,batch in enumerate(series_batches(SAMPLE['prompt'],shared,paired)):
                    tokens=answer_length(i,paired)
                    request=CompletionRequest.model_validate(completion(batch,tokens))
                    check(request.return_token_ids and request.prompt==(batch[0] if len(batch)==1 else batch)
                          and max(map(len,batch))+tokens<=parsed.max_model_len
                          and sum(map(len,batch))<=parsed.max_num_batched_tokens,'INDEX_PROMPTS')
        if SEPARATE_OFF_SCORES:
            check(scope=={TOKEN_ONLY_NAME},'OUTPUT_SCORE_SCOPE')
            for scores in (False, True):
                req=CompletionRequest.model_validate(completion(SAMPLE['prompt'][:3],4,off_scores=scores))
                check(req.temperature==0 and req.seed==42 and req.max_tokens==4 and req.return_token_ids
                      and req.logprobs==(1 if scores else None),'OUTPUT_SCORE_INPUT')
        if RANDOM_TRIAL:
            check(scope=={scoped.SAMPLING_NAME},'SAMPLING_SCOPE')
            for width,tokens in ((1,4),(2,4),(3,4),(8,4),(1,8),(1,128)):
                batch=SAMPLE['prompt'][:width]
                for stochastic in (False,True):
                    req=CompletionRequest.model_validate(trial_request(batch,tokens,stochastic))
                    check(req.temperature==(0.8 if stochastic else 0) and req.seed==42 and req.ignore_eos
                          and req.return_token_ids and req.max_tokens==tokens
                          and req.prompt==(batch[0] if V41 and width==1 else batch),'SAMPLING_REQUEST')
        if ROLES and scoped.CLIP in scope:
            for batch in scoped.text_waves():
                request=CompletionRequest.model_validate(completion(batch,4))
                check(request.prompt==(batch[0] if V41 and len(batch)==1 else batch) and
                      max(map(len,batch))+4<=parsed.max_model_len and
                      sum(map(len,batch))<=parsed.max_num_batched_tokens,'POSITION_PROMPTS')
        samples = [[list(range(30,94))]] if V41 and not MULTI else [SAMPLE['prompt'][:n] for n in (1,2,3,8)]
        for sample in samples:
            parsed_body = CompletionRequest.model_validate(completion(sample, 1 if V41 else 4))
            if TOKEN_ONLY_OUTPUT:
                check(scope=={TOKEN_ONLY_NAME} and parsed_body.logprobs is None
                      and parsed_body.return_token_ids,'NONFINITE_TOKEN_PROTOCOL')
            if V41 and MEASURE:
                scored=(CompletionRequest.model_validate(completion(sample,4,off_scores=True))
                        if SEPARATE_OFF_SCORES else parsed_body)
                check(scored.logprobs==1 and scored.return_tokens_as_token_ids
                      and scored.prompt==parsed_body.prompt and scored.return_token_ids,
                      'REFERENCE_SCORE_PROTOCOL')
            check(parsed_body.return_token_ids and parsed_body.prompt == (sample[0] if V41 and len(sample)==1 else sample),
                  'REQUEST_PROTOCOL')
        from demoncat.runtime.vllm_ascend.worker_extension.qwen38.physical_storage_witness import PhysicalStorageWitness
        save('precheck', dict(software=software(), parsed=parsed_model, args=ARGS, launch=LAUNCH, qualification_granted=False,
              middleware=[c.__name__ for c in middleware], local_only=True, plugin=plugin_ready(),acl=cann,
              measure=MEASURE, devices_used=False))
        return
if __name__ == '__main__':
    launch()
