"""Build a local, unpublished review ZIP from the installed wheel and gated evidence."""
import configparser
import io
import json
from pathlib import Path
import subprocess as sp
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from q4_compare19 import pack
from q4_preflight19 import D, O, check, sha, read
from service_review20 import read_archive
from service_trial21 import WHEEL
from gates_admission21 import evidence, GATES

ROOT=O/'service20'
BASE=O.parent
FOLDER='evidence/v4-blue-20261214/service20/'
MAXIMUM={'q4':9,'v41':8}


def release_scope(record,model):
    check(model in MAXIMUM and record['model']==model and record['build']==WHEEL and record['complete']
          and not any(record[k] for k in ('site_elf','qualification_granted','a3_hardware')),
          'UNAPPROVED_SCOPE')
    expected=[dict(index=i,name=k,complete=True) for i,k in enumerate(GATES,1)]
    check(expected==record['gates'],'INCOMPLETE_GATE')
    check(record['routes']==[2*MAXIMUM[model]+1]*2 and
          record['variants']==dict(dcat=MAXIMUM[model],cfe=MAXIMUM[model],reopen=1)
          and record['rows']['dcat']==record['rows']['cfe']==8 and record['recovered']==MAXIMUM[model],
          'MISSING_VARIANT')


def contents(model,source):
    index=read(ROOT/'gates.json')
    check(index['published'] is False and not index['qualification_granted'],'UNPUBLISHED_ONLY')
    item,=[r for r in index.get('admission21',[]) if r['model']==model]
    release_scope(item,model)
    detail=read(ROOT/item['source'])
    rev=item['window']
    check(sha((ROOT/item['source']).read_bytes())==item['sha256']
          and detail==evidence(model,rev,detail['baseline'],detail['load']),'REPLAY')
    check(model!='q4' or detail['pressure'] is True,'MISSING_LOAD')
    accepted=set(detail['commands']['dcat'])
    check(detail['native'] and detail['installation'] and detail['contract'] and detail['activation']
          and detail['isolated_tests'] and detail['unique_catalogue'] and detail['reuse']
          and len(accepted)==MAXIMUM[model] and accepted==set(detail['commands']['cfe'])==set(detail['linked']),
          'UNVERIFIED_NAME')
    selected=[r for r in detail['records'] if r['public'] in accepted]
    check(all(set(r['routes'])>={'dcat','cfe'} and r['calculation_reuse'] and
              all(o['audit'] and o['recovered'] and o['accepted'] for o in r['observations']) for r in selected),
          'MISSING_RECOVERY')
    folder=Path('.codex-tmp/dcat-blue-1215-service-'+rev)
    raw,_,original=read_archive(folder)
    check(original['archive']==detail['archive'],'RAW_ARCHIVE')
    template,={v for k,v in raw.items() if k.endswith('/candidate.cfe')}
    cfg=configparser.ConfigParser(interpolation=None,strict=True)
    cfg.read_string(template.decode('utf8'))
    eligible={cfg[k]['mechanism'] for k in cfg.sections()}
    check(len(eligible)==len(cfg.sections())==9 and eligible==accepted|set(detail['limits']),'TEMPLATE')
    build=read(ROOT/'build-dev5.json')
    wheel=build['wheel']
    binary=(folder/'in'/wheel).read_bytes()
    check(sha(binary)==WHEEL,'BINARY')
    out={wheel:binary,'registered.cfe':template}
    base=['gates.json','field-batch21.md','identity21.md','admission21.md','build-dev4.json',
          'cpu-dev4-groups.json','tp8-q2-dev4.json','tp8-q3-dev4.json','tp8-v3-dev4.json',
          'links-q2.json','links-q3.json','links-v2.json','links-v3.json','catalogue.json',
          'q4-a3-import21.json','qan2-review.json','n2-review.json','vn2-review.json','nload1-review.json',
          'r5-review.json','r6-review.json','r6-drift.json','modules.tsv']
    for k in sorted(set(item['evidence'])|set(base)):
        check(k==Path(k).name and Path(k).suffix in ('.md','.tsv','.json'),'EVIDENCE_PATH')
        payload=(ROOT/k).read_bytes()
        if k in item['evidence']:
            check(sha(payload)==item['evidence'][k],'STALE_INDEX:'+k)
        out[FOLDER+k]=payload
    for name in ('fault-contracts-41.json','fault-contracts-41.source.json'):
        out['evidence/'+name]=(BASE/name).read_bytes()
    for name in ('upgrade19/q4-baseline.json','upgrade19/v41-baseline.json',
                 'upgrade19/q4-a2-41.md','upgrade19/q4-a3-41.md','upgrade19/v41-a3-41.md',
                 'review19/findings.md','active41-q4.md','active41-v41.md'):
        out['evidence/v4-blue-20261214/'+name]=(O/name).read_bytes()
    out[FOLDER+'README.md']=(ROOT/'field-batch21.md').read_bytes()
    out['README.md']=(D/'README-service21.md.in').read_bytes()
    out['manifest.json']=pack(dict(status='LOCAL_REVIEW_ONLY',published=False,model=model,
        source_commit=build['commit'],evidence_commit=source,
        wheel=wheel,wheel_sha256=WHEEL,archive_sha256=detail['archive'],
        deployment_sha256=detail['scope']['group']['deployment_sha256'],
        admitted_for_review=sorted(accepted),not_enabled=detail['limits'],
        variants=selected,registration=False,qualification_granted=False,
        a3_device_verified=False,field_elf_verified=False,
        raw_proof='offline archive retained by blue team',cfe_sha256=sha(template)))
    return out


def archive(files):
    check('SHA256SUMS' not in files and all(not Path(k).anchor and not k.startswith("/") and ":" not in k and '..' not in Path(k).parts
          and '\\' not in k and not k.lower().endswith(('.py','.pyc','.sh','.pyd','.so','.exe','.dll')) for k in files),'UNEXPECTED_OVERLAY')
    sums=''.join(sha(v)+'  '+k+'\n' for k,v in sorted(files.items()))
    output=io.BytesIO()
    with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for k,v in sorted(dict(files,SHA256SUMS=sums.encode()).items()):
            info=ZipInfo(k,(2026,12,15,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,v,compress_type=ZIP_DEFLATED,compresslevel=9)
    data=output.getvalue()
    with ZipFile(io.BytesIO(data)) as z:
        check(z.testzip() is None and z.read('SHA256SUMS')==sums.encode()
              and all(z.read(k)==v for k,v in files.items()),'ARCHIVE')
    return data

def main(model):
    # Only a committed evidence snapshot can be prepared. No Git writes, upload or tag.
    git=['git','--work-tree=.','-c','core.bare=false']
    commit=sp.check_output(git+['rev-parse','HEAD'],text=True).strip()
    files=contents(model,commit)
    for k,v in files.items():
        if k.startswith('evidence/') or k=='README.md':
            p=BASE/k[len('evidence/'):] if k!='README.md' else D/'README-service21.md.in'
            if k==FOLDER+'README.md':
                p=ROOT/'field-batch21.md'
            path=p.resolve().relative_to(Path.cwd().resolve()).as_posix()
            check(sp.check_output(git+['show',commit+':'+path])==v,'UNCOMMITTED_DOC:'+path)
    data=archive(files)
    check(data==archive(files),'NON_REPRODUCIBLE')
    dst=Path('.codex-tmp/local-review21')
    dst.mkdir(exist_ok=True)
    path=dst/('projection-'+model+'-dev1505-'+commit[:12]+'.zip')
    if path.exists():
        check(path.read_bytes()==data,'IMMUTABLE_BUNDLE')
    else:
        with path.open('xb') as out:
            out.write(data)
    print(json.dumps(dict(file=path.name,bytes=len(data),files=len(files)+1,
                          sha256=sha(data),build=WHEEL,commit=commit,published=False)))


if __name__=='__main__':
    main(sys.argv[1])
