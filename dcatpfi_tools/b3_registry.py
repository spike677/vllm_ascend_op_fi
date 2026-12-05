"""B.3 adapter for the unchanged DemonCAT/CFE command grammar.

Candidate routing is distinct from qualification: exporting a section never
registers a recipe. The dedicated service owns mode, admission and live state.
"""
import argparse
import json
from pathlib import Path
import sys
from .b3_cli import main as cli_main
from .records import section,unsection
from fault_injection.b3.catalogue import LIBRARY
from fault_injection.b3.generic_catalogue import MODES

NAMES=frozenset(LIBRARY)|{f'generic.{target}.{mode}' for target,modes in MODES.items() for mode in modes}


def cfe_text():
    lines=['# B.3 candidate; 47 library recipes + 20 generic capabilities; no qualification grant','']
    for name in sorted(NAMES):
        lines.extend(['['+section(name)+']','mechanism = '+name,
                      '+ = dcatpfi-registry enable #mechanism#',
                      '? = dcatpfi-registry status #mechanism#',
                      '- = dcatpfi-registry disable #mechanism#',''])
    return '\n'.join(lines)


def main(argv=None):
    p=argparse.ArgumentParser(prog='dcatpfi-registry');commands=p.add_subparsers(dest='action',required=True)
    for action in ('list','show','enable','status','disable'):
        q=commands.add_parser(action)
        if action in ('show','enable','disable'):q.add_argument('mechanism')
        if action=='status':q.add_argument('mechanism',nargs='?')
        if action=='list':q.add_argument('--all',action='store_true')
    q=commands.add_parser('export-cfe');q.add_argument('--output',required=True)
    a=p.parse_args(argv)
    if a.action=='export-cfe':
        target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('x',encoding='utf8',newline='\n') as stream:stream.write(cfe_text())
        print(json.dumps(dict(path=str(target.resolve()),recipes=len(NAMES),qualification_granted=False)))
        return 0
    name=unsection(a.mechanism) if getattr(a,'mechanism',None) else None
    if name is not None and name not in NAMES:
        print('未知 B.3 机制，请先执行 list');return 4
    verb={'list':'list','show':'show','enable':'inject','status':'query','disable':'clean'}[a.action]
    return cli_main([verb]+([name] if name else []))


if __name__=='__main__':raise SystemExit(main())
