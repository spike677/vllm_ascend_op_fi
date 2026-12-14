"""Local operator utilities. No upload, remote file access or automatic admission."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
from .position_groups import review, require, ownership
from .position_adapter import development
from .records import CapabilityRecords, digest, load, sha_file
from .position_view import view


def write(path,value):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write('\n')


def survey(port,request,folder):
    """One dedicated local service. No binding or parameter mutation."""
    def call(route,body=None):
        data=None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(
                'http://127.0.0.1:'+str(port)+route,data=data,headers={'Content-Type':'application/json'}),timeout=600) as f:
            return json.loads(f.read() or '{}')
    from .position_profiles import compare,ordered
    route=request.get('route','/v1/completions')
    require(route in ('/v1/completions','/v1/chat/completions'),'INVALID_ROUTE')
    def infer(k):
        row=call(route,request.get('body',request))
        write(folder/(k+'.json'),row)
        require(len(row['choices'])>0,'EMPTY_RESPONSE')
        return ordered(row,request.get('expected',1))
    def census(stage):
        require(not call('/is_paused')['is_paused'],'OTHER_PAUSE')
        require(call('/pause?mode=wait&clear_cache=false',{})['status']=='paused','PAUSE')
        results=call('/collective_rpc',dict(method='census14',args=[stage],timeout=360))['results']
        write(folder/('census14-'+stage+'.json'),results)
        require(all('error' not in w for w in results),'CHECK_RANK_ERRORS_SERVICE_PAUSED')
        review(results)
        if stage=='end':
            require(all(w['detached'] and w['events'] for w in results),'DETACH_UNPROVEN')
            require(identities==sorted((w['rank'],w['pid']) for w in results),'RANK_DRIFT')
        require(call('/resume',{})['status']=='resumed','RESUME_FAILED')
        return sorted((w['rank'],w['pid']) for w in results)
    folder.mkdir(parents=True,exist_ok=False)
    try:
        infer('warm')
        baseline=infer('baseline')
        repeat=infer('repeat')
        identities=census('start')
        try:
            observed=infer('observed')
        finally:
            census('end')
        after=infer('unbound')
        result=compare(baseline,repeat,observed,after)
        write(folder/'comparison.json',result)
        require(result['verdict']=='EXACT',result['verdict'])
        return result
    finally:
        write(folder/'hashes.json',{f.name:sha_file(f) for f in folder.glob('*.json')})


def reports(cfg,facts,path):
    from .position_diagnostics import build
    db=CapabilityRecords(cfg['path'],cfg['slot'],cfg['deployment_identity'])
    rows=db.rows()
    require(rows,'STALE_DEPLOYMENT')
    results={}
    for k,row in rows.items():
        results[k]=dict(build(k,row,facts),record_sha256=digest(row))
    write(path,dict(slot=db.slot,deployment_sha256=db.key,reports=results))
    return dict(diagnostics=str(Path(path).resolve()),diagnostics_sha256=sha_file(path))


def select(rows,name,module,layer,tensor,rank,facts):
    """Only a selector within a pinned, reviewed site. Never reduce group membership."""
    groups=review(facts)
    require(rank in groups,'RANK_SET')
    site=module+('.'+tensor if tensor else '')
    row=rows[name]
    require(row['candidate'] and site in row['trials'],'UNPLANNED_SITE')
    if layer is not None:
        require(layer>=0 and str(layer) in module.split('.'),'LAYER_MISMATCH')
    owners=ownership(name,facts,module)
    require(owners[rank],'NOT_OWNER')
    return dict(name=name,site=site,selected_rank=rank,participants=sorted(groups),owners=owners)


def trial(a):
    from .position_single import run
    plan=load(a.plan)
    facts=load(a.facts)
    require(plan['facts_sha256']==sha_file(a.facts),'FACTS_DRIFT')
    spec=select(plan['rows'],a.name,a.module,a.layer,a.tensor,a.rank,facts)
    spec['plan_sha256']=sha_file(a.plan)
    spec['request_sha256']=sha_file(a.request)
    require(plan['request_sha256']==spec['request_sha256'],'REQUEST_DRIFT')
    request=load(a.request)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    def rpc(route,body=None):
        data=None if body is None else json.dumps(body).encode()
        req=urllib.request.Request('http://127.0.0.1:'+str(int(a.port))+route,data=data,
                                   headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=600) as f:return json.loads(f.read() or '{}')
    def group(action):
        return rpc('/collective_rpc',dict(method='position14',args=[action,a.name,spec['site'],spec['plan_sha256']],timeout=360))['results']
    def call(action,value):
        if action=='infer':return rpc('/v1/completions',request)['choices']
        if action=='rpc':return group(value)
        if action=='pause':
            require(not rpc('/is_paused')['is_paused'],'OTHER_PAUSE')
            return rpc('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        if action=='resume':return rpc('/resume',{})['status']=='resumed'
        if action=='health':
            rpc('/health')
            return True
        raise ValueError(action)
    try:
        expected={w['rank']:w['pid'] for w in facts}
        actual=group('check')
        require(len(actual)==len(expected) and not any('error' in w for w in actual)
                and {w['rank']:w['pid'] for w in actual}==expected,'SAME_INSTANCE_REQUIRED')
        result=run(spec,facts,call,lambda k,x:write(out/(k+'.json'),x))
        write(out/'result.json',result)
        return result
    except Exception as exc:
        write(out/'failure.json',dict(error=str(exc),instruction='隔离专用服务，核对 close 和 after。缺恢复证明时重启。'))
        raise
    finally:
        write(out/'hashes.json',{f.name:sha_file(f) for f in out.glob('*.json')})


def native(args):
    if args.source:
        require(args.build_dir and not Path(args.build_dir).exists(),'NEW_BUILD_DIRECTORY_REQUIRED')
        subprocess.run(['cmake','-S',args.source,'-B',args.build_dir],check=True)
        subprocess.run(['cmake','--build',args.build_dir,'--parallel','2'],check=True)
    path=Path(args.library).resolve(strict=True)
    actual=sha_file(path)
    require(args.sha256==actual,'LIBRARY_SHA_REQUIRED:'+actual)
    lib=ctypes.CDLL(str(path),mode=getattr(os,'RTLD_NOW',0)|ctypes.RTLD_LOCAL)
    for name in args.symbol:
        require(name.isidentifier(),'INVALID_SYMBOL')
        getattr(lib,name)
    return dict(library=str(path),sha256=actual,symbols=args.symbol,qualification_granted=False)


def main():
    ap=argparse.ArgumentParser()
    commands=ap.add_subparsers(dest='command',required=True)
    def cmd(name,*keys):
        p=commands.add_parser(name)
        for key in keys:p.add_argument('--'+key,required=True)
        return p
    p=cmd('profile','model','profile','out')
    for key in ('max-seqs','context'):p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--image')
    p.add_argument('--image-limit',type=int,default=0)
    p.add_argument('--block',type=int,default=128)
    p=cmd('discover','port','request','out')
    cmd('plan-head','facts','request','rules','module','out')
    cmd('record','folder','plan','facts','out')
    cmd('match','facts','rules','out')
    cmd('reports','config','facts','facts-sha256','out')
    cmd('diagnose','config','public')
    cmd('proposal','config','name','out')
    p=cmd('trial','port','plan','facts','request','out','name','module')
    p.add_argument('--rank',type=int,required=True)
    p.add_argument('--layer',type=int)
    p.add_argument('--tensor',default='')
    p=cmd('native','library')
    p.add_argument('--symbol',action='append',required=True)
    for key in ('sha256','source','build-dir'):p.add_argument('--'+key)
    a=ap.parse_args()
    if a.command in ('record','plan-head'):
        from .position_review import record,propose
        value=record(a.folder,a.plan,a.facts) if a.command=='record' else propose(a.facts,a.request,a.rules,a.module)
        write(a.out,value)
        return dict(path=a.out,sha256=sha_file(a.out),qualification_granted=False)
    if a.command=='profile':
        from .position_profiles import request
        data=request(a.profile,a.model,max_seqs=a.max_seqs,context=a.context,image=a.image,
                     image_limit=a.image_limit,block=a.block)
        write(a.out,data)
        return dict(profile=a.profile,inputs=data['inputs'],sha256=sha_file(a.out))
    if a.command=='discover':return survey(int(a.port),load(a.request),Path(a.out))
    if a.command=='match':
        data=development(load(a.facts),load(a.rules))
        write(a.out,dict(facts=sha_file(a.facts),rules=sha_file(a.rules),candidates=data,qualification_granted=False))
        return dict(entries=len(data))
    if a.command=='trial':return trial(a)
    if a.command=='native':return native(a)
    if a.command=='diagnose':return view(a.config,a.public)['ledger_view']
    cfg=load(a.config)
    if a.command=='reports':
        require(sha_file(a.facts)==a.facts_sha256,'FACTS_DRIFT')
        return reports(cfg,load(a.facts),a.out)
    db=CapabilityRecords(cfg['path'],cfg['slot'],cfg['deployment_identity'])
    write(a.out,db.proposal(a.name))
    return dict(status='PENDING_REVIEW',sha256=sha_file(a.out))


if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,indent=2))
