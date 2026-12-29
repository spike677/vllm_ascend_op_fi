"""Bounded normal image inference, without a service plugin, fault API or control socket."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import urllib.request

import visual_cases as cases

V41 = os.environ.get('DCAT_SERVICE_PROFILE')=='v41-tp2-ep2'
OUT = Path('/evidence')
BASE = 'http://127.0.0.1:19729'
WORKER = ('dcatpfi_tools.service_tp_observer.ObserverWorker' if 'DCAT_DISCOVERY_TP' in os.environ
          else 'dcatpfi_tools.service_discovery.ReadOnlyWorker')
MIDDLEWARE = 'dcatpfi_tools.service_discovery.Discovery'
COMMAND = ['vllm','serve','/model','--served-model-name','acceptance','--host','127.0.0.1',
           '--port','19729','--tensor-parallel-size','2','--distributed-executor-backend','mp',
           '--dtype','bfloat16','--quantization','ascend','--enforce-eager','--enable-prefix-caching',
           '--async-scheduling','--enable-prompt-tokens-details','--max-model-len','8192',
           '--max-num-seqs','8','--max-num-batched-tokens','8192','--seed','42',
           '--limit-mm-per-prompt','{"image":1,"video":0}','--gpu-memory-utilization','0.8',
           '--trust-remote-code','--worker-extension-cls',WORKER,'--middleware',MIDDLEWARE]


if V41:
    BASE = 'http://127.0.0.1:19731'
    COMMAND = ['vllm','serve','/model','--served-model-name','acceptance',
               '--host','127.0.0.1','--port','19731','--tensor-parallel-size','2',
               '--enable-expert-parallel','--distributed-executor-backend','mp',
               '--dtype','bfloat16','--load-format','dummy','--quantization','ascend',
               '--enforce-eager','--no-enable-prefix-caching','--no-async-scheduling',
               '--block-size','128','--max-model-len','2048','--max-num-seqs',
               '8' if os.environ.get('DCAT_DEDICATED_TASK') in ('v41-batched-queries','v41-batched-shared','v41-batched-routed') else '1',
               '--max-num-batched-tokens','2048','--gpu-memory-utilization','0.64',
               '--seed','42','--limit-mm-per-prompt','{"image":1}',
               '--worker-extension-cls',WORKER,'--middleware',MIDDLEWARE]


def image_span():
    """Execute the installed V4.1 tokenizer and patch transform, never the model."""
    from io import BytesIO
    from PIL import Image
    from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer
    from vllm.models.deepseek_v41.common.mm_preprocess import (
        load_image, image_token_types, validate_image_sentinel_ids, IMAGE_PLACEHOLDER)
    cfg=json.loads(Path('/model/config.json').read_bytes())
    vision=cfg['vision_config']
    tokenizer=DeepseekV41Tokenizer.from_pretrained('/model',local_files_only=True)
    validate_image_sentinel_ids(tokenizer)
    image=cases.images()[0]
    prompt=tokenizer.apply_chat_template(cases.request(image,4)['messages'],enable_thinking=False)
    token=tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
    cases.require(token==cfg['image_token_id']==129264 and prompt.count(token)==1 and
                  cfg['text_config']['num_hidden_layers']==4 and vision['num_hidden_layers']==32,'SENTINEL')
    with Image.open(BytesIO(cases.base64.b64decode(image['base64'],validate=True))) as rgb:
        patches,h,w,a,b=load_image(rgb,patch_size=vision['patch_size'],
              downsample_ratio=vision['downsample_ratio'],max_n_token=vision['max_image_tokens'],
              min_pixels=vision['min_pixels'],max_wh_ratio=vision['max_wh_ratio'])
    count=image_token_types(a,b).numel()
    cases.require(list(patches.shape)==[1521,3,14,14] and count==184,'PATCHES')
    return dict(placeholder=token,vit_grid=[h,w],llm_grid=[a,b],patches=list(patches.shape),
                image_tokens=count,expanded=len(prompt)-1+count,tokenizer=type(tokenizer).__name__)


def request_json(path, body):
    cases.require(path==cases.ENDPOINT,'ENDPOINT')
    return urllib.request.Request(BASE+path,data=json.dumps(body).encode('utf8'),
                                  headers={'Content-Type':'application/json'},method='POST')


def save(label, record):
    with (OUT/(label+'.json')).open('x',encoding='utf8') as out:
        json.dump(record,out,ensure_ascii=False,sort_keys=True,indent=2)
    print(label,flush=True)


def check_env():
    from dcatpfi_tools.service_discovery import environment
    environment(os.environ)
    cases.require(os.environ.get('DCAT_DISCOVERY_DIR')==str(OUT)
                  and os.environ.get('DCAT_DISCOVERY_SCOPE')=='image'
                  and not os.path.lexists('/tmp/dcatpfi/control.sock'),'ISOLATION')


def preflight():
    from vllm.entrypoints.cli.serve import ServeSubcommand, FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from dcatpfi_tools import service_discovery
    from fault_injection.b3.service_worker import software
    from fault_injection.b3.service_catalogue import PATCH_NAMES
    from fault_injection.b3.service_visual_site import SOURCES
    cases.require(not list(Path('/dev').glob('davinci*')),'PREFLIGHT_DEVICE')
    parser=FlexibleArgumentParser()
    cli=ServeSubcommand()
    cli.subparser_init(parser.add_subparsers())
    args=parser.parse_args(COMMAND[1:])
    cli.validate(args)
    args.model=args.model_tag
    cfg=AsyncEngineArgs.from_cli_args(args)
    service_discovery.validate(args)
    service_discovery.unarmed()
    cases.require(callable(service_discovery.final_request) and
                  os.environ.get('DCAT_DISCOVERY_FINAL')=='before_stop','FINAL_MODE')
    cases.require(cfg.enforce_eager and cfg.enable_prefix_caching is (not V41)
                  and cfg.async_scheduling is (not V41) and cfg.tensor_parallel_size==2
                  and cfg.max_num_seqs==(1 if V41 else 8) and not cfg.language_model_only
                  and not cfg.skip_tokenizer_init and bool(cfg.enable_expert_parallel)==V41
                  and cfg.model=='/model','CONFIG')
    cases.verify(ChatCompletionRequest)
    save('precheck',dict(discovery=True,final='before_stop',plugin=False,trial=False,argv=COMMAND,software=software(),
                          control=False,roles=PATCH_NAMES,expected_sources=SOURCES['v41' if V41 else 'q4'],
                          preprocessing=image_span() if V41 else None,
                          framework_plugins=os.environ['VLLM_PLUGINS'].split(','),
                          images=[x['sha256'] for x in cases.images()],devices_used=False,
                          qualification_granted=False))


def finish(process, start):
    """Collect a one-shot idle snapshot while native EngineCore is still available."""
    from dcatpfi_tools.service_discovery import final_request
    trigger = final_request(OUT)
    target = OUT/'discovery-final.json'
    cases.require(not target.exists() and not trigger.exists(),'STALE_FINAL')
    trigger.touch(exist_ok=False)
    until=time.monotonic()+70
    while time.monotonic()<until:
        cases.require(process.poll() is None,'EARLY_STOP')
        if target.exists():
            try:
                data=json.loads(target.read_bytes())
            except json.JSONDecodeError:
                pass  # The worker may still be writing the exclusive file.
            else:
                cases.require('error' not in data and data.get('phase')=='before_stop' and
                              data.get('startup_sha256')==trigger.name.split('-')[-1] and
                              data.get('identity')==start['identity'] and
                              data.get('sites')==start['sites'] and
                              data.get('bindings') is False and data.get('plugin') is False,
                              'FINAL_IDENTITY')
                return
        time.sleep(0.2)
    raise TimeoutError('FINAL_STATUS')


def run():
    t=time.monotonic()
    process=subprocess.Popen(COMMAND)
    cause='startup'
    try:
        while time.monotonic()-t<1580:
            cases.require(process.poll() is None,'SERVICE_EXIT')
            try:
                with urllib.request.urlopen(BASE+'/health',timeout=5) as response:
                    if response.status==200:
                        break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError('STARTUP')
        cause='inventory'
        check_env()
        report=json.loads((OUT/'discovery-startup.json').read_bytes())
        cases.require(len(report['members'])==2 and not report['bindings'] and
                      not report['plugin'] and not report['qualification_granted'],'DISCOVERY')
        cause='inference'
        waves=[]
        for k, indices in enumerate([*cases.cases(V41),cases.cases(V41)[-1]]):
            cases.require(process.poll() is None and time.monotonic()-t<2770,'WINDOW')
            data=cases.run(sys.modules[__name__],'image-wave-'+str(k),indices,4)
            waves.append(data)
        cases.require(waves[-1]['prompts']==waves[-2]['prompts'],'REPEAT')
        check_env()
        cause='before_stop'
        finish(process, report)
        save('completed',dict(argv=COMMAND,final='before_stop',discovery=True,plugin=False,
             qualification_granted=False,trial=False,waves=[len(x['tokens']) for x in waves],
             repeat_tokens_equal=waves[-1]['tokens']==waves[-2]['tokens']))
        cause='completed'
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(100)
        save('release',dict(reason=cause,exit=process.returncode,elapsed=time.monotonic()-t,
             removed=not os.path.lexists('/tmp/dcatpfi/control.sock')))


if __name__=='__main__':
    check_env()
    if sys.argv[1]=='--imports':
        preflight()
    elif sys.argv[1]=='--offline':
        run()
    else:
        raise ValueError('OPERATION')
