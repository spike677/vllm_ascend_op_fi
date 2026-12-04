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
    summary=result['summary']
    # Presentation only: use the same rank order, same-prefix forced decode
    # positions and validity rules as the frozen offline summarizer.
    pairs=[]
    for worker in sorted(result['record']['workers'],key=lambda w:w['rank']):
        for phase in worker['phases']:
            if phase['phase']!='fault_tf' or phase.get('teacher_forcing') is not True:continue
            for row in phase.get('logits',[]):
                value=row.get('statistics')
                if (isinstance(value,dict) and row['position']>0 and value.get('same_prefix') is True
                    and all(type(value.get(k)) in (int,float) and math.isfinite(value[k]) for k in ('base_nll','fault_nll'))):
                    pairs.append((value['base_nll'],value['fault_nll']))
    base=fault=None
    if not summary['nll_reason'] and pairs:
        base=statistics.mean(b for b,f in pairs);fault=statistics.mean(f for b,f in pairs)
    def exp(value):
        try:return math.exp(value) if value is not None else None
        except OverflowError:return None
    values=(('ΔNLL',summary['delta_nll_mean']),('PPL 比值',summary['ppl_ratio']),
            ('非有限值数量',summary['nonfinite_count']),('测量题数',len(result['record'].get('answers',[]))),
            ('基线 NLL',base),('故障 NLL',fault),('基线 PPL',exp(base)),('故障 PPL',exp(fault)))
    lines=[label+' : '+(repr(value) if value is not None else 'N/A') for label,value in values]
    if summary['nll_reason']:lines.append('原因 : '+summary['nll_reason'])
    elif any(v is not None and exp(v) is None for v in (base,fault)):lines.append('原因 : PPL_DISPLAY_OVERFLOW')
    return '\n'.join(lines)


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
        print(json.dumps(dict(path=str(args.output.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
        return code if code in (0,4,5) else 5
    except (ValueError,OSError) as error:
        print(str(error));return getattr(error,'code',4)


if __name__=='__main__':raise SystemExit(main())
