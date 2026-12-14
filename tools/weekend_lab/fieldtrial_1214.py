"""Run the actual dedicated field driver on a blue TP2 deployment after install checks."""
from v4_1214 import BASE,OUT,pack,json,sys,sha,launch,controller
from pack_field17 import profile,build as zipbytes
from q4_field17 import PIN
RUN="""def run():
    import q4_driver17
    from q4_field17 import digest,canonical
    save('state',dict(phase='field-preflight'))
    sys.argv=['driver',name,str(port)]
    q4_driver17.run()
    f=json.loads(Path('field.json').read_bytes())
    assert f['host']['image']==cmd[cmd.index('--entrypoint')+2]
    assert f['host']['devices']==['/dev/davinci2','/dev/davinci5'] and f['host']['matches_blue_artifacts']
    assert all('910' in x['hardware'] for x in f['workers'])
    for row in ROWS:
        save('state',dict(phase='field-'+str(row)))
        sys.argv=['driver',name,str(port),'--row',str(row),'--reviewed-sha',digest(canonical(f))]
        try:q4_driver17.run()
        finally:
            for path in Path('row-'+str(row)).glob('*'):
                if path.is_file():Path('return-'+str(row)+'-'+path.name).write_bytes(path.read_bytes())
        assert json.loads(Path('return-'+str(row)+'-result.json').read_bytes())['complete']
"""
def build(model,rev):
    assert model=='q4' and rev.startswith('fieldtrial-r')
    group='qfollow-r3'
    files=profile(group)
    h=sha(zipbytes())
    check=json.loads((OUT/'q4-field17-install.json').read_bytes())
    assert check['zip_sha256']==h and check['image']==PIN
    kit='/home/dcat-q38-full-20261201/dcat-blue-1214-field-'+h[:16]
    name='dcat-blue-1214-q4-'+rev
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
    files['run_window.py']=controller(RUN.replace('ROWS','[18]'))
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
