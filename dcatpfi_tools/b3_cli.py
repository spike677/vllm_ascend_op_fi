"""Candidate front end: unchanged dcat verbs, fixed B.3 names and JSON receipts."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shlex
import sys
import urllib.request
import urllib.error
import uuid
from .b3_display import description,location
from .b3_public_names import PUBLIC,internal_name,row_filter


def parse(argv):
    words=shlex.split(argv[0]) if len(argv)==1 else argv
    parser=argparse.ArgumentParser(prog='dcat')
    parser.add_argument('verb',choices=('list','show','inject','query','clean'))
    parser.add_argument('name',nargs='?')
    parser.add_argument('--row',type=int)
    values=parser.parse_args(words)
    if values.verb in ('show','inject','clean') and not values.name:parser.error('此命令需要机制名')
    if values.row is not None and values.verb!='list':parser.error("--row 只用于 list")
    return values


def call(base,action,payload):
    if not base.startswith('http://127.0.0.1:'):raise ValueError('B3_PRIVATE_CONTROL_URL_REQUIRED')
    request=urllib.request.Request(base+'/b3/control',data=json.dumps(dict(action=action,payload=payload)).encode(),
        headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=180) as response:return json.loads(response.read())


def execute(values,request):
    action={'list':'list','show':'inspect','inject':'enable','query':'status','clean':'clean'}[values.verb]
    if values.verb in ('query','clean') and values.name:
        status=request('status',{})
        if status['exit_code']!=0:return status
        recipes={r['value'].get('recipe',{}).get('name') for r in status['ranks'] if r['value'].get('owner') is not None}
        if recipes!={values.name}:return dict(exit_code=4,code='B3_NAMED_ACTIVE_RECIPE_MISMATCH',state_unchanged=True)
    payload=dict(name=values.name) if values.verb in ('show','inject') else {}
    if values.verb=='inject':payload['owner']='dcat-'+uuid.uuid4().hex
    return request(action,payload)


def render(values,result):
    lines=_render(values,result)
    rows=result.get('ranks',[])
    if result['exit_code']==0 and values.verb in ('inject','query','clean') and rows and len(rows)!=2:
        lines.append('警告：当前 TP 组合未验证')
    return lines


def _render(values,result):
    code=result['exit_code'];name=values.name or 'B.3'
    if code:
        return [f'[未完成] {name}',str(result.get('code','部分 rank 拒绝，请查看详情')),
                '服务已隔离，需要重启专用实例' if result.get('recovery_required') else
                '未改动状态，服务可继续' if result.get('state_unchanged') and result.get('service_healthy',True) else '请查看服务状态']
    if values.verb=='list':
        rows=result['ranks'];recipes=rows[0]['value']['recipes'];lines=[]
        for title,kind in (('故障库配方','library'),('通用能力（不对应故障库行）','generic')):
            lines.append(title)
            for name,e in sorted(PUBLIC.items()):
                key=e['internal_name']
                if e['kind']!=kind or key not in recipes:continue
                if values.row is not None and values.row not in e['source_rows']:continue
                good=all(r['value']['recipes'].get(key,{}).get('supported') for r in rows)
                unverified=any(r['value']['recipes'].get(key,{}).get('applicability',{}).get('environment')=='UNVERIFIED_ENVIRONMENT' for r in rows)
                label=('可用；当前 TP 组合未验证' if unverified else '可用') if good else '当前环境不适用'
                lines.append(name+'  '+label)
        return lines
    if values.verb=='show':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        if not all(r.get('supported') for r in rows):return [name,'当前环境不适用',str(first.get('reason','详情中列出原因'))]
        title,effect=description(first['recipe'])
        unverified=any(r.get('applicability',{}).get('environment')=='UNVERIFIED_ENVIRONMENT' for r in rows)
        state='状态：可用；警告：当前 TP 组合未验证' if unverified else '状态：可用'
        metadata=PUBLIC.get(name,{})
        sources=metadata.get('source_rows',[])
        suffix=('（库行 '+','.join(map(str,sources))+'）') if sources else ('（通用能力）' if metadata else '')
        if metadata.get('limits'):effect+='；最多 '+str(metadata['limits']['max_actual_token_rows'])+' 个有效 token 行，超出整次拒绝'
        return [name+' · '+title+suffix,'作用：'+effect,'位置：'+location(first['recipe'],rows),state]
    if values.verb=='query':
        rows=[r['value'] for r in result['ranks']];first=rows[0]
        return [name+' · '+('已开启' if first.get('owner') else '未开启'),
                '请求 '+str(first.get('request_count',0))+'；调度帧 '+str(first.get('frame_count',0)),
                '算子调用 '+str(sum(t['applied'] for t in first.get('targets',[])))+
                '；失败 '+str(sum(t['failed'] for r in rows for t in r.get('targets',[])))]
    elapsed=result.get('elapsed_seconds',0)
    return [f'[已完成] {name} · {elapsed:.3f} 秒',
            '已恢复，可以继续服务' if values.verb=='clean' else '已开启，可发送推理请求']


def main(argv=None):
    values=parse(sys.argv[1:] if argv is None else argv)
    base=os.environ.get('DCAT_B3_URL','http://127.0.0.1:18949')
    try:
        if values.row is not None:row_filter('row'+str(values.row))
        routed=argparse.Namespace(**vars(values))
        if values.name:routed.name=internal_name(values.name)
    except ValueError as error:
        result=dict(exit_code=4,code=str(error),state_unchanged=True)
    else:
        try:result=execute(routed,lambda action,payload:call(base,action,payload))
        except Exception as error:result=dict(exit_code=5,code=str(error),control_transport_error=True)
        result['public_name']=values.name
        result['source_metadata']=PUBLIC.get(values.name)
        if values.verb=='list':result['public_catalogue']={n:e for n,e in PUBLIC.items() if values.row is None or values.row in e['source_rows']}
    root=Path(os.environ.get('DCAT_B3_OPERATIONS',str(Path.home()/'.local/state/dcatpfi-b3/operations')))
    root.mkdir(parents=True,exist_ok=True)
    path=root/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')+'-'+values.verb+'-'+uuid.uuid4().hex+'.json')
    path.write_text(json.dumps(dict(command=vars(values),**result),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('\n'.join(render(values,result)))
    print(('详情：' if sys.stdout.isatty() else 'JSON_FILE=')+str(path.resolve()))
    return result['exit_code']


if __name__=='__main__':raise SystemExit(main())
