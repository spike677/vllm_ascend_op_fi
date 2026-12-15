"""Blue controller only. Run unmodified profile driver bytes from the field ZIP."""
from pack18 import read_zip,FIELD,sha,pack,D,O,ROOT
from v4_1214 import launch,controller
from fieldtrial_1214 import RUN,PIN
from pathlib import Path
import sys,json

def prepare_q(package,profile,revision,rows=None):
    raw=Path(package).read_bytes()
    h=sha(raw)
    checked=json.loads((O/'review18'/('q4-nodevice-'+h[:12]+'.json')).read_bytes())
    assert checked['zip_sha256']==h and checked['image_id']==PIN and checked['status']=='PASSED'
    assert checked['checker_sha256']==sha((D/'target_check18.py').read_bytes())
    kit='/home/dcat-q38-full-20261201/check18-'+h[:16]+'-'+checked['checker_sha256'][:12]+'/kit'
    base='profiles/'+profile+'/'
    files={k[len(base):]:b for k,b in read_zip(raw).items() if k.startswith(base)}
    ids=json.loads(files['qkv-site.json'])['rows']
    if rows:
        assert set(rows)<=set(ids)
        ids=rows
    name='dcat-blue-1214-q4-'+revision
    cmd=['docker','run','--cidfile','/home/dcat-q38-full-20261201/'+name+'/container.id',
         '--runtime','runc','--name',name,'--label','owner=demoncat','--label','dcat.task=contracts-'+name,
         '--network','host','--cpus','16','--memory','256g','--shm-size','8g']
    for dev in ['davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc']:cmd+=['--device','/dev/'+dev]
    for mount in ['/home/dcat-q38-full-20261201/'+name+':/evidence',kit+':/kit:ro',kit+'/native:/native:ro',
                  '/home/dcat-q38-full-20261201/qwen4-s0-20261208/model:/model:ro',
                  '/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro','/usr/local/dcmi:/usr/local/dcmi:ro',
                  '/usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro','/dev/null:/etc/ld.so.preload:ro']:
        cmd+=['-v',mount]
    cmd+=['--entrypoint','bash',PIN,'/evidence/launch.sh']+json.loads(files['arguments.json'])
    files['launch.json']=pack(cmd)
    files['launch.sh']=b'exec bash /kit/q4_service17.sh\n'
    files['package.json']=pack(dict(sha256=h,profile=profile,rows=ids))
    files['run_window.py']=controller(RUN.replace('ROWS',repr(ids)).replace(" and f['host']['matches_blue_artifacts']",""))
    return name,files

if __name__=='__main__':
    rows=[int(v) for v in sys.argv[4:] if v.isdigit()]
    launch(*prepare_q(*sys.argv[1:4],rows=rows))
