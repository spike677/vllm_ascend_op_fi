"""Freeze a paired-image replay, preserving the original four-layer artifacts."""
from v4_1214 import BASE,OUT,sha,pack,launch,identity,json,sys
from micro_1214 import projected
from projection_1214 import build as projection

def build(model,rev):
    assert model=='v4'
    old=BASE/'dcat-blue-1214-v4-entry-r2'
    name='dcat-blue-1214-'+model+'-'+rev
    src=identity('v1a')['config_id']
    dest=identity('v1b')['config_id']
    assert src!=dest
    sums=json.loads((old/'SHA256SUMS.json').read_bytes())
    assert all(sha((old/k).read_bytes())==h for k,h in sums.items())
    assert all(sums[k]==sha(v) for k,v in projected().items())
    if rev.startswith('cross23-'):
        name,files=projection(model,rev)
        cmd=json.loads(files['launch.json'])
    else:
        files={k:(old/k).read_bytes() for k in json.loads((old/'input.json').read_bytes())}
        assert json.loads((old/'state.json').read_bytes())['phase']=='FINISHED'
        files['launch.sh']=files.pop('service.sh')
        assert files['launch.sh'].count(src.encode())==1
        files['launch.sh']=files['launch.sh'].replace(src.encode(),dest.encode())
        cmd=[x.replace(old.name,name) for x in json.loads(files['launch.json'])]
        entry=json.loads(files['eligible.json'])
        assert len(entry)==34 and sum(len(r['sites']) for r in entry.values())==90
        for r in entry.values():
            r['source_deployment']=r.pop('deployment')
            r['deployment']=sha(pack(dict(source=r['source_deployment'],image=dest,script=sha(files['launch.sh']))))
        files['eligible.json']=pack(entry)
    idx=cmd.index('--entrypoint')+2
    assert cmd[idx]==src
    cmd[idx]=dest
    cmd[cmd.index('--label')+3]='dcat.task=contracts-'+name
    assert cmd[cmd.index('--label')+2]=='--label'
    files['launch.json']=pack(cmd)
    files['paired.json']=pack(dict(source=src,image=dest,source_window=old.name if not rev.startswith('cross23-')
             else 'dcat-blue-1214-v4-projection-r2',transfer_qualification=False))
    return name,files

if __name__=='__main__':launch(*build(*sys.argv[1:3]))
