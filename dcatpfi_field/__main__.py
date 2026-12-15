"""Run only in an isolated replica. This never opens a public server or submits prompts."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

from .contract import aggregate, catalog

def parse_engine(argv):
    from vllm.entrypoints.cli.serve import make_arg_parser,validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    parser=make_arg_parser(FlexibleArgumentParser(prog='vllm serve'))
    settings=parser.parse_args(argv)
    if getattr(settings,'model_tag',None) is not None:settings.model=settings.model_tag
    validate_parsed_serve_args(settings)
    return settings

def prerequisite(settings):
    if not getattr(settings,'enforce_eager',False):
        return 'EAGER_REQUIRED'
    if getattr(settings,'worker_extension_cls',None):
        return 'KEEP_EXISTING_WORKER_EXTENSION'
    if (getattr(settings,'data_parallel_size',1) or 1)!=1 or getattr(settings,'headless',False):
        return 'USE_EXISTING_ENGINE_API'
    return 'READY_TO_DISCOVER'

async def inspect_replica(args,settings):
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client
    settings.worker_extension_cls='dcatpfi_field.worker.ReadOnly'
    async with build_async_engine_client(settings) as engine:
        outputs=await engine.collective_rpc('dcat_inventory_v1',timeout=180.0,args=(args.target.split('-')[0],))
        return aggregate(args.target,args.image_id,outputs,args.ranks)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--target',required=True,choices=['q4-a2','q4-a3','v41-a3'])
    p.add_argument('--image-id',required=True)
    p.add_argument('--ranks',nargs='+',type=int,required=True)
    p.add_argument('--args-json',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inspect-replica',action='store_true')
    a=p.parse_args()
    if a.out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
    import re
    if not re.fullmatch(r'sha256:[a-f0-9]{64}',a.image_id):raise ValueError('IMAGE_ID')
    if min(a.ranks)<0 or len(a.ranks)!=len(set(a.ranks)):raise ValueError('RANK_SET')
    spec=catalog(a.target.split('-')[0])
    raw=a.args_json.read_bytes()
    argv=json.loads(raw)
    if type(argv)!=list or not argv or not all(type(s)==str for s in argv):raise ValueError('ARGUMENT_ARRAY')
    report=dict(target=a.target,args_sha256=hashlib.sha256(raw).hexdigest(),declared_image_id=a.image_id,
        status='STARTED',stage='parse',injected=False,inference_requested=False,
        qualification_granted=False,reference_zip_sha256=spec['zip_sha256'])
    try:
        settings=parse_engine(argv)
        status=prerequisite(settings)
        report.update(status=status,declared_capacity=getattr(settings,'max_num_seqs',None),
                      declared_tp=getattr(settings,'tensor_parallel_size',None),
                      declared_ep=getattr(settings,'enable_expert_parallel',None))
        if a.inspect_replica and status=='READY_TO_DISCOVER':
            report['stage']='worker_inventory'
            report.update(asyncio.run(inspect_replica(a,settings)))
            report['status']='INVENTORY_ONLY'
    except BaseException as exc:
        report.update(status='FAILED',error_type=type(exc).__name__)
        raise
    finally:
        with a.out.open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,sort_keys=True,indent=2)
        print(report['status'],a.out,hashlib.sha256(a.out.read_bytes()).hexdigest())
    if a.inspect_replica and report['status']!='INVENTORY_ONLY':return 4
    return 0

if __name__=='__main__':sys.exit(main())
