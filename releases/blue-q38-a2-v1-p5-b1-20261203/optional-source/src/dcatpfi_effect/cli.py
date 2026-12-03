"""CLI client for an already-running trusted measurement endpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat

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
    keys=('delta_nll_mean','ppl_ratio','nll_reason','kl','js','top1_agreement',
          'reference_token_fault_rank_median','relative_l2','nonfinite_count','first_nonfinite',
          'first_divergent_token','text_changed')
    lines=['Metric | Value','--- | ---']
    lines += [k+' | '+json.dumps(summary[k],ensure_ascii=False,sort_keys=True) for k in keys]
    lines += ['', 'Question | Baseline | Fault', '--- | --- | ---']
    lines += [a['question_id']+' | '+json.dumps(a['base_text'],ensure_ascii=False)+' | '+json.dumps(a['fault_text'],ensure_ascii=False)
              for a in result['record']['answers']]
    return '\n'.join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('baseline','measure','report'):
        run=sub.add_parser(action);run.add_argument('mechanism')
        run.add_argument('--socket',default=os.environ.get('DCAT_EFFECT_SOCKET'))
        run.add_argument('--suite',choices=('validation4','extension8'),default='validation4')
        run.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if not args.socket:raise ValueError('EFFECT_TRUSTED_SOCKET_REQUIRED')
        # Reserve the result first, so a collision cannot discard a completed run.
        with args.output.open('xb') as stream:
            try:
                result=exchange(args.socket,dict(schema=SCHEMA,action=args.action,mechanism=args.mechanism,suite=args.suite))
            except Exception as error:
                result=dict(schema=SCHEMA,exit_code=5,error=dict(type=type(error).__name__,reason=str(error)))
            raw=json.dumps(result,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
            stream.write(raw)
        print(json.dumps(dict(path=str(args.output.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())))
        code=result.get('exit_code',5)
        if code==0:
            print(render(result['result']) if args.action=='report' else json.dumps(result['result'],ensure_ascii=False,sort_keys=True))
        return code if code in (0,4,5) else 5
    except (ValueError,OSError) as error:
        print(str(error));return 4


if __name__=='__main__':raise SystemExit(main())
