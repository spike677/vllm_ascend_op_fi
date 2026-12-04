"""CLI client for an already-running trusted measurement endpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import math
import statistics

SCHEMA='dcat.optional_effect.rpc.v1'
LIMIT=32*1024*1024


def exchange(path, request):
    path=Path(path)
    info=path.lstat()
    if (not path.is_absolute() or not stat.S_ISSOCK(info.st_mode)
            or info.st_mode & 0o077 or path.is_symlink()):
        raise ValueError('EFFECT_PRIVATE_DEPLOYMENT_SOCKET_REQUIRED')
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as connection:
        connection.settimeout(1800)
        connection.connect(str(path))
        connection.sendall(json.dumps(request).encode()+b'\n')
        data=bytearray()
        while not data.endswith(b'\n'):
            chunk=connection.recv(min(65536,LIMIT+1-len(data)))
            if not chunk:raise ValueError('EFFECT_RESPONSE_TRUNCATED')
            data.extend(chunk)
            if len(data)>LIMIT:raise ValueError('EFFECT_RESPONSE_BUDGET_EXCEEDED')
    result=json.loads(data)
    if result.get('schema')!=SCHEMA:raise ValueError('EFFECT_RESPONSE_SCHEMA_INVALID')
    return result


def render(result):
    from dcatpfi_tools.display_renderer import render as display
    return display('report',{'result':result}).rstrip()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('baseline','measure','report'):
        run=sub.add_parser(action);run.add_argument('mechanism')
        run.add_argument('--socket')
        run.add_argument('--suite',choices=('validation4','extension8'),default='validation4')
        run.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if not args.socket:
            from dcatpfi_tools.service_index import resolve
            args.socket=resolve(args.mechanism,endpoint='effect')['socket']
        # Reserve the result first, so a collision cannot discard a completed run.
        with args.output.open('xb') as stream:
            try:
                result=exchange(args.socket,dict(schema=SCHEMA,action=args.action,mechanism=args.mechanism,suite=args.suite))
            except Exception as error:
                result=dict(schema=SCHEMA,exit_code=5,error=dict(type=type(error).__name__,reason=str(error)))
            raw=json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
            stream.write(raw)
        code=result.get('exit_code',5)
        if code==0:
            print(render(result['result']) if args.action=='report' else json.dumps(result['result'],ensure_ascii=False,sort_keys=True))
        import sys
        print(('详情：' if sys.stdout.isatty() else 'JSON_FILE=')+str(args.output.resolve()))
        return code if code in (0,4,5) else 5
    except (ValueError,OSError) as error:
        print(str(error));return getattr(error,'code',4)


if __name__=='__main__':raise SystemExit(main())
