"""Owner-operated real terminal demonstration; never produces screenshots."""
import json, os, shlex, sys, time
from pathlib import Path
from b1_controller import main
from b1_host_driver import DCAT, VENV, http


def run_manual(root,sockets,source,process):
    root,sockets,source=map(Path,(root,sockets,source));directory=root/'normal'
    deadline=time.monotonic()+600
    while not (directory/'ready.json').exists():
        if process.poll() is not None:raise RuntimeError('DEMO_CONTAINER_EXITED')
        if time.monotonic()>deadline:raise TimeoutError('DEMO_READY_TIMEOUT')
        time.sleep(1)
    ready=json.loads((directory/'ready.json').read_bytes());socketdir=sockets/'normal'
    Path(DCAT).with_name('cfe.cnf').write_bytes((directory/'cfe.cnf').read_bytes())
    health=http(socketdir/'inference.sock','GET','/health')
    if health.get('ready') is not True:raise ValueError('DEMO_SERVICE_NOT_READY')
    base=dict(DCATPFI_VENV=VENV,DCAT_REFERENCE_HOST=str(source/'reference_host'),PATH=str(Path(DCAT).parent)+':'+VENV+'/bin:'+os.environ['PATH'],
        DCAT_L3=str(directory/'frontend-l3.json'),DCAT_EFFECT_SOCKET=str(socketdir/'effect.sock'),
        DCAT_DEMO_HTTP_SOCKET=str(socketdir/'inference.sock'),DEMONCAT_RUNTIME_DIR=str(root/'owner-runtime'))
    for row,name in ((18,'18.variance_under4'),(14,'external.row14_int8_token_post'),(7,'external.module_input_gain')):
        values=dict(base,DCAT_SOCKET=ready['product_sockets'][name])
        body='unset PYTHONPATH DCAT_SESSION\n'+''.join('export '+key+'='+shlex.quote(value)+'\n' for key,value in values.items())
        body+='export DCAT_DEMO_OUTPUT='+shlex.quote(str(root/f'owner-row{row}-'))+'$(date +%s%N)\n'
        (root/f'row{row}.env').write_text(body)
    (root/'owner-demo-ready.json').write_text(json.dumps(dict(status='READY_FOR_OWNER_REAL_TERMINAL',
        health=health,entry=DCAT,environment_files=[str(root/f'row{n}.env') for n in (18,14,7)],
        demo_script=str(source/'tools/legacy-cfe-bin/demo.sh'),
        finish_file=str(root/'owner-finish'),deadline_seconds=3300),indent=2)+'\n')
    deadline=time.monotonic()+3300
    while not (root/'owner-finish').exists():
        if process.poll() is not None:raise RuntimeError('DEMO_SERVICE_EXITED')
        if time.monotonic()>deadline:raise TimeoutError('DEMO_OWNER_WINDOW_ENDED')
        time.sleep(1)
    # Request the normal service closing boundary. It validates both-rank audit;
    # an uncleared active injection fails that boundary and is cleaned in finally.
    result=dict(status='PASSED',kind='OWNER_FINISHED_NOT_AUTOMATED_QUALIFICATION')
    (directory/'host-complete.json').write_text(json.dumps(result)+'\n')
    return result


if __name__=='__main__':main(sys.argv[1],host_driver=run_manual,scenarios=('normal',))
