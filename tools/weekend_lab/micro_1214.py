"""Read-only metadata projection. No weight downloads, no registration."""
from v4_1214 import BASE, D, OUT, ROOT, sha,pack,launch,controller,identity
import json,sys

def projected():
    root=ROOT/'.codex-tmp/ds14/v4-0731'
    a,b=[(root/f).read_bytes() for f in ('config.json','quant_model_description.json')]
    assert sha(a)=='6c6cdc4a47e00e41137081429b95bd5c1cf91ba62e87309d1398431de7f4a8e1'
    assert sha(b)=='4838a071aa32923328521f2e28c384da36f5bfa4bbada5f54d093c99d9cc5909'
    c,q=json.loads(a),json.loads(b)
    assert c['num_hidden_layers']==43 and c['num_hash_layers']==3
    c.update(num_hidden_layers=4,compress_ratios=c['compress_ratios'][:4],num_nextn_predict_layers=0,dspark_target_layer_ids=[])
    assert c['compress_ratios']==[0,0,4,128]
    q={k:v for k,v in q.items() if not k.startswith('mtp.') and k!='optional' and
       (not k.startswith('layers.') or int(k.split('.')[1])<4)}
    assert all(q[f'layers.{i}.ffn.experts.{j}.w{w}.weight']=='W8A8_DYNAMIC'
               for i in range(4) for j in range(256) for w in (1,2,3))
    return {'config.json':pack(c),'quant_model_description.json':pack(q)}

def prepare(model,rev,run=None):
    old=BASE/'dcat-blue-v41-1212-micro-r2'
    name='dcat-blue-1214-'+model+'-'+rev
    cmd=[s.replace(old.name,name).replace('19676','19703' if model=='v4' else '19705') for s in json.loads((old/'launch.json').read_bytes())]
    shell=(old/'launch.sh').read_bytes()
    if model=='v4':
        files=projected()
        cmd[cmd.index('--entrypoint')+2]=identity('v1a')['config_id']
        cmd.remove('--language-model-only')
    else:
        assert model=='v41'
        from v41_micro import projected as project41
        files=project41()[0]
    if run is None:
        run='def run():'+(old/'run_window.py').read_text().split('def run():')[1].split('def main():')[0]
    else:
        shell=shell.replace(b'VLLM_SERVER_DEV_MODE=0',b'VLLM_SERVER_DEV_MODE=1 PYTHONPATH=/evidence:${PYTHONPATH:-}')
        for wh in (OUT/'yellow-kit').glob('*.whl'):files[wh.name]=wh.read_bytes()
        shell=shell.replace(b'cd /tmp',b'cd /tmp\npython -m pip install --no-index --no-deps --no-compile /evidence/demoncat*.whl\npython -m pip install --no-index --no-deps --no-compile /evidence/dcatpfi*.whl')
        cmd.extend(['--worker-extension-cls','trial_worker.Probe'])
        for f in ('control','geometry','trial_worker'):
            files[f+'.py']=(OUT/'yellow-kit'/(f+'.py')).read_bytes()
        if model=='v41':
            files['trial_worker41.py']=(OUT/'yellow-kit/trial_worker41.py').read_bytes()
            cmd[-1]='trial_worker41.Probe'
    files.update({'launch.json':pack(cmd),'launch.sh':shell,'run_window.py':controller(run)})
    return name,files

if __name__=='__main__':launch(*prepare(sys.argv[1],sys.argv[2]))
