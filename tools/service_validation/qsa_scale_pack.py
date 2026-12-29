"""Local-only, byte-preserving distribution of msProbe statistics. No git/network actions."""
import json
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from qsa_scale_statistics import PHASES, TRIO, inspect
from qsa_scale_review import review, check, load, digest, PUBLIC


def encode(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def put(out,name,b):
    path=out/name
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        f.write(b)


def write_zip(path,members):
    path.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(path,'x') as z:
        for target,b in sorted(members.items()):
            z.writestr(ZipInfo(target,date_time=(1980,1,1,0,0,0)),b,
                       compress_type=ZIP_DEFLATED,compresslevel=8)
    with ZipFile(path) as z:
        check(len(z.namelist())==len(members) and set(z.namelist())==set(members)
              and all(z.read(k)==data for k,data in members.items()),'ZIP_BYTES')


def package(run,out):
    import torch
    torch.set_num_threads(1)
    source=run/'orig'
    root=source/'device'
    inputs=load(run/'in/inputs.json')
    for key,sha in inputs.items():
        check(Path(key).name==key and digest(run/'in'/key)==sha,'STAGED_INPUT')
    for arm in ('check','device'):
        index=load(source/arm/'files.json')
        check(set(index)=={p.relative_to(source/arm).as_posix()
              for p in (source/arm).rglob('*') if p.is_file() and p!=source/arm/'files.json'},'FILES')
        check(all(digest(source/arm/path)==sha for path,sha in index.items()),'ORIGINAL_BYTES')
        state=load(source/arm/'state.json')
        check(state['inputs']==digest(run/'in/inputs.json') and state['phase']=='FINISHED','SEALED')
    result=review(root)
    stats=inspect(root)
    after=(root/'after.txt').read_text()
    check(all(f'No running processes found in NPU {i}' in after for i in (2,5)),'CARD_RELEASE')
    zips=[]
    raw_map=[]
    detail=result.pop('activation_edges')
    internal=run/'edge-review.json'
    b=encode(dict(positions=detail,**result))
    if not internal.exists():
        internal.write_bytes(b)
    check(internal.read_bytes()==b,'PRIVATE_REVIEW')
    out.mkdir(parents=True,exist_ok=False)
    identities=load(root/'startup.json')[0]['identity']
    receipts={}
    for stage in ('show','enable','ready','query','clean','disabled'):
        item=load(root/f'scale-{stage}.json')
        receipts[stage]=dict(command=load(root/f'scale-{stage}-command.json'),
            service=item.get('service'),active_key=item.get('active_key'),
            recovery=item.get('recovery_proven'),sha256=digest(root/f'scale-{stage}.json'))
    wheel,=[k for k in inputs if k.endswith('.whl')]
    obs_failures=[s for s in (root/'trial.log').read_text(errors='replace').splitlines()
                  if 'data_collect failed' in s]
    warnings=dict(collector_failures=len(obs_failures),
                  triton_uint64=sum('Triton forward_output_data_collect failed' in s and
                                     'DT_UINT64' in s and 'aclnnMax' in s for s in obs_failures),
                  log_sha256=digest(root/'trial.log'))
    result.update(wheel=wheel,wheel_sha256=inputs[wheel],image=state['image'],model=state['model'],
                  collector_warnings=warnings,service_config=load(root/'starting.json')['argv'],
                  end_state={k:v for k,v in load(root/'exit-ack-0.json').items() if k!='query'},
                  inputs=state['inputs'],archive=digest(run/'original.tar.gz'),
                  software=[v['versions'] for v in identities],receipts=receipts,
                  private_edge_evidence_sha256=digest(internal),
                  release=load(root/'release.json'),after=digest(root/'after.txt'),
                  recovery_tokens_equal=result['phases']['baseline']['tokens']==result['phases']['restored']['tokens'],
                  published=False,qualification_granted=False)
    request=load(root/'scale-baseline.json')[0]['input_sha256']
    # Build the request with the frozen test tool. The submitted byte hash is checked.
    payload=dict(model='acceptance',messages=[dict(role='user',content='Sort 6, 3, 8 in increasing order.')],
                 max_tokens=8,ignore_eos=True,seed=42,temperature=0,logprobs=True,top_logprobs=5,
                 return_token_ids=True,chat_template_kwargs=dict(enable_thinking=False))
    check(sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==request,'REQUEST_RECEIPT')
    common={'inference_result.json':encode(result),'statistics_review.json':encode(stats),
            'request.json':encode(payload)}
    if (run/'side-joined.json').is_file():
        common['crosscheck.json']=(run/'side-joined.json').read_bytes()
    for name in ('dcat_qsa_observer.py','qsa_scale_trial.py','qsa_scale_window.py'):
        common['collector/'+name]=(run/'in'/name).read_bytes()
    for name in ('qsa_scale_review.py','qsa_scale_statistics.py','qsa_scale_pack.py'):
        common['review/'+name]=Path(__file__).with_name(name).read_bytes()
    labels={'baseline':'baseline','active':'fault','restored':'restored'}
    groups={}
    for phase,group in labels.items():
        parts={}
        for rank in (0,1):
            w=root/'scale-observation'/f'worker-{rank}'
            pairs=[(w/'config.json',f'{group}/config_rank{rank}.json')]
            for row in stats['steps']:
                if row['phase']!=phase or row['rank']!=rank:
                    continue
                for name in TRIO:
                    file=Path('observation')/('step'+str(row['step']))/f'rank{rank}'/name
                    pairs.append((w/file,group+'/'+file.as_posix()))
            for src,dest in pairs:
                b=src.read_bytes()
                raw_map.append(dict(file=dest,archive_member='data/cases/'+dest,source=src.relative_to(source).as_posix(),
                                    bytes=len(b),sha256=sha256(b).hexdigest()))
                put(out,dest,b)
                parts['data/cases/'+dest]=b
        b=(root/f'scale-{phase}.json').read_bytes()
        put(out,group+'/inference.json',b)
        parts[f'data/cases/{group}/inference.json']=b
        groups[group]=parts
    common['source_mapping.json']=encode(dict(archive_sha256=result['archive'],files=raw_map,
                            statistics=stats['steps'],original_step_and_rank=True))
    for name,b in common.items():
        put(out,name,b)
        groups['baseline']['data/common/'+name]=b
    for group,parts in groups.items():
        parts['MANIFEST-'+group+'.json']=encode({n:dict(sha256=sha256(b).hexdigest(),bytes=len(b))
                                                 for n,b in parts.items()})
        f=out/'downloads'/(group+'.zip')
        write_zip(f,parts)
        zips.append(dict(group=group,path=f.relative_to(out).as_posix(),sha256=digest(f),bytes=f.stat().st_size))
    put(out,'manifest.json',encode(dict(schema='row31b.tp2.mix.v1',public=PUBLIC,archives=zips,
                                     source_mapping_sha256=digest(out/'source_mapping.json'),raw_records=len(raw_map),published=False)))
    put(out,'verify_downloads.py',Path(__file__).with_name('qsa_scale_downloads.py').read_bytes())
    put(out,'.gitattributes',b'* -text\n')
    return result


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trial',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    pack=package(args.trial,args.out)
    print(pack['archive'],pack['logical_rows'],pack['recovery_tokens_equal'])
