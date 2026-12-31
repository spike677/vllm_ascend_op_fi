"""B.3 adapter for the unchanged DemonCAT/CFE command grammar.

Candidate routing is distinct from qualification: exporting a section never
registers a recipe. The dedicated service owns mode, admission and live state.
"""
import argparse
import json
from pathlib import Path
import sys
from .b3_cli import main as cli_main
from .b3_display import sampling_help
from .records import section,selector
from .b3_public_names import PUBLIC,row_filter,command_catalogue

NAMES=frozenset(PUBLIC)


def cfe_text(names=NAMES, *, resident_task=None):
    lines=['# B.3 validation only, no qualification grant','']
    options=''
    if resident_task is not None:
        from .b3_public_names import resident_entry
        from fault_injection.b3.service_projection_plan import ROUTED_MODULE
        public,_=resident_entry(resident_task)
        if set(names)!={public}:
            raise ValueError('SERVICE_MIXED_RESIDENT_SCOPE')
        lines.extend(['# Dedicated routed W4 only. Stop holds all traffic pending an authorized restart.',''])
        options=' --module-glob '+ROUTED_MODULE
    for name in sorted(names):
        lines.extend(['['+section(name)+']','mechanism = '+name,
                      '+ = dcatpfi-registry enable #mechanism#'+options,
                      '? = dcatpfi-registry status #mechanism#',
                      '- = dcatpfi-registry disable #mechanism#',''])
    return '\n'.join(lines)


def _refresh_catalogue(transport):
    """Use the live controller only for an authorized, still-deferred reader."""
    if transport is None:
        return
    from fault_injection.b3.bindings.config import settings
    cfg = settings()
    if (cfg is None or 'attention.alias_write_loss' not in cfg.permit
            or not cfg.current.is_file() or not cfg.socket.exists()):
        return
    folder = cfg.directory()
    if (folder / 'cold').is_file() and not (folder / 'alias.json').exists():
        result = transport('list', {})
        if result['exit_code']:
            raise ValueError(result.get('code', 'SERVICE_RESOLUTION_FAILED'))


def main(argv=None, *, names=NAMES, transport=None, resident_task=None, visible=None):
    help_text=sampling_help(names if visible is None else visible,sys.argv[1:] if argv is None else argv)
    p=argparse.ArgumentParser(prog='dcatpfi-registry',epilog=help_text)
    commands=p.add_subparsers(dest='action',required=True)
    for action in ('list','show','enable','status','disable'):
        q=commands.add_parser(action,epilog=help_text)
        if action in ('show','enable','disable'):q.add_argument('mechanism')
        if action=='enable':
            q.add_argument('--layers');q.add_argument('--module-glob')
            q.add_argument('--allow-restart', action='store_true')
        if action=='status':q.add_argument('mechanism',nargs='?')
        if action=='list':
            q.add_argument('--all',action='store_true');q.add_argument('--class',dest='row_class')
    q=commands.add_parser('export-cfe',epilog=help_text);q.add_argument('--output',required=True)
    formats=q.add_mutually_exclusive_group()
    formats.add_argument('--format',choices=('sibling',),help='导出双线全部宿主别名到新目录，生成 cfe.cnf 和 pfi_aliases.json')
    formats.add_argument('--paired-field',action='store_true',help='生成当前专用任务的字面 CFE 与命令清单，输出必须为新目录')
    a=p.parse_args(argv)
    if visible is not None and a.action in ('list', 'export-cfe'):
        names = visible
    if a.action=='export-cfe':
        try:
            _refresh_catalogue(transport)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            print(str(error), file=sys.stderr)
            return 4
        if a.paired_field or a.format=='sibling':
            from .service_paired_commands import export, export_sibling
            try:
                report=(export_sibling(a.output) if a.format=='sibling' else
                        export(a.output,names,resident_task=resident_task))
            except (ValueError,OSError,KeyError,TypeError) as error:
                print(str(error),file=sys.stderr)
                return 4
            print(json.dumps(report))
            return 0
        # Emit explicit sampler commands only. The compatibility alias remains
        # accepted by the registry for older status and recovery invocations.
        if names!=NAMES:
            names={n for n,e in command_catalogue(names).items() if 'alias_of' not in e}
        data=cfe_text(names,resident_task=resident_task)
        target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf8',newline='\n') as stream:stream.write(data)
        print(json.dumps(dict(path=str(target.resolve()),recipes=len(names),qualification_granted=False)))
        return 0
    name = getattr(a, 'mechanism', None)
    if name and visible is None:
        name = selector(name)
    # Native requests share the CLI's checked JSON receipt path, even for a typo.
    if visible is None and name is not None and name not in names:
        print('未知 B.3 机制，请先执行 list');return 4
    verb={'list':'list','show':'show','enable':'inject','status':'query','disable':'clean'}[a.action]
    filters=['--allow-restart'] if getattr(a, 'allow_restart', False) else []
    if getattr(a,'row_class',None):
        try:row=row_filter(a.row_class,command_catalogue(names))
        except ValueError as error:print(str(error));return 4
        filters=['--row',str(row)]
    for attr,flag in (('layers','--layers'),('module_glob','--module-glob')):
        if getattr(a,attr,None) is not None:filters.extend([flag,getattr(a,attr)])
    return cli_main([verb]+([name] if name else [])+filters, names=names, transport=transport)


if __name__=='__main__':raise SystemExit(main())
