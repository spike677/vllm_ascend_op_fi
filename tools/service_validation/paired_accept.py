"""Single-entry field validation on an existing, explicitly admitted service.

This tool cannot start a service, approve an operation, clear a hold or restart.
Its CLI path uses the installed wheel. The audit path never opens a socket.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from dcatpfi_tools import service_dedicated_worker as worker, service_paired_commands as export
from dcatpfi_tools.b3_public_names import service_public_names
from dcatpfi_tools.service_install import installed_files
from . import paired_commands,paired_q4,paired_text_io
from .dedicated_review import require


def selected(directory,implementation,version):
    """Both the selected task and the literal registry expansion must be fixed."""
    require(worker.paired_layout()==('q4',2),'COLLECT_PROFILE')
    task=os.environ.get('DCAT_DEDICATED_TASK')
    if worker.ep_resident():
        names={export.resident_entry(task)[0]}
        rows=export.records(names,resident_task=task)
    else:
        rows=export.records(set(service_public_names()))
    parsed=paired_commands.read(Path(directory),installed=implementation,records=rows)
    raw=(Path(directory)/'paired.cfe').read_bytes()
    record=(Path(directory)/'commands.json').read_bytes()
    doc=json.loads(record)
    require(raw==export.render(rows) and doc['version']==version and doc['commands']==rows
            and record==(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode(),
            'COLLECT_EXPORT')
    return rows,dict(task=task,implementation=implementation,version=version,
                     cfe_sha256=sha256(raw).hexdigest(),commands_sha256=sha256(record).hexdigest(),
                     public=sorted(parsed),actions=len(parsed)*3,entry='RESTART_REQUIRED'
                     if worker.ep_resident() else 'DEDICATED',
                     field_elf_proven=False,qualification_granted=False)


def parser():
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('operation',choices=('check','collect','audit'))
    cli.add_argument('--export',type=Path,required=True)
    cli.add_argument('--installed',required=True)
    cli.add_argument('--run')
    cli.add_argument('--public')
    cli.add_argument('--program',choices=('dcat','dcatpfi-registry','gdn-preflight'))
    cli.add_argument('--serve-argv',type=Path)
    cli.add_argument('--receipts',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    return cli


def launch(args):
    from vllm.entrypoints.cli.serve import ServeSubcommand,FlexibleArgumentParser
    from vllm.engine.arg_utils import AsyncEngineArgs
    from dcatpfi_tools.service_dedicated import validate
    require(isinstance(args,list) and all(type(a) is str for a in args)
            and args[:2]==['vllm','serve'],'COLLECT_ARGV')
    # Parse only the operator's actual native arguments. Never invoke serve.
    serve=ServeSubcommand()
    root=FlexibleArgumentParser()
    serve.subparser_init(root.add_subparsers())
    opts=root.parse_args(args[1:])
    serve.validate(opts)
    opts.model=opts.model_tag
    cfg=AsyncEngineArgs.from_cli_args(opts)
    paired_q4.configuration(opts,cfg)
    validate(opts)
    return opts,cfg


def run(ns):
    software=installed_files()
    require(software['sha256']==ns.installed,'COLLECT_INSTALL')
    rows,plan=selected(ns.export,ns.installed,software['version'])
    if ns.operation=='check':
        require(all(x is None for x in (ns.program,ns.run,ns.public,ns.serve_argv,ns.receipts)),
                'COLLECT_STATIC_ONLY')
        return plan
    require(plan['entry']=='DEDICATED','COLLECT_RESTART_SEPARATE')
    require(ns.run and ns.public in plan['public'] and ns.serve_argv,'COLLECT_TARGET')
    if ns.operation=='audit':
        require(ns.receipts and ns.program is None,'COLLECT_ARCHIVE')
    else:
        require(ns.receipts is None and ns.program and worker.environment().name==ns.run,
                'COLLECT_LOCAL')
    argv=ns.serve_argv.read_bytes()
    opts,cfg=launch(json.loads(argv))
    case,=[item for item in rows if item['public']==ns.public]
    args=dict(run=ns.run,installed=ns.installed,public=ns.public)
    if ns.operation=='audit':
        require((ns.receipts/'field/commands.json').read_bytes()==(ns.export/'commands.json').read_bytes()
                and (ns.receipts/'field/paired.cfe').read_bytes()==(ns.export/'paired.cfe').read_bytes(),
                'COLLECT_EXPORT_DRIFT')
        result=paired_text_io.replay(ns.receipts,**args,expected=paired_q4.configuration(opts,cfg),
                                    variant=case['internal'],records=rows)
        require(result['cfe_sha256']==plan['cfe_sha256'],'COLLECT_EXPORT_DRIFT')
    else:
        entry=None if ns.program=='gdn-preflight' else ns.program
        result=paired_text_io.run_one(opts,cfg,**args,program=entry)
    return dict(plan,run=ns.run,selected=ns.public,program=ns.program,operation=ns.operation,
                argv_sha256=sha256(argv).hexdigest(),result=result)


def main():
    opts=parser().parse_args()
    require(sys.flags.isolated and not os.environ.get('PYTHONPATH'),'COLLECT_CLEAN_RUNTIME')
    # Reserve the output name before any calls. Keep a first failure marker.
    with opts.output.open('x',encoding='utf-8') as target:
        try:
            data=json.dumps(run(opts),sort_keys=True,allow_nan=False)
        except BaseException as error:
            json.dump(dict(failed=True,operation=opts.operation,error=type(error).__name__,
                           qualification_granted=False),target)
            raise
        target.write(data+'\n')
