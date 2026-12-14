"""Hash-pinned ModelSlim samples. Identify by executed RMS layer, not a guessed weight."""
from more_1214 import RUN,original,launch,D,pack,controller,json,sys
from quant17 import LOCK,project

def build(model,rev):
    slot=model if model in ('v4','v41') else 'v41'
    old,files=original(slot,rev)
    name=old.replace('-'+slot+'-','-'+model+'-')
    cmd=[s.replace(old,name) for s in json.loads(files['launch.json'])]
    if model in LOCK:
        projected,description=project(model)
        files.update(projected)
        files['mapping.json']=pack(description)
        if model.startswith('glm'):cmd.remove('--language-model-only')
        cmd[cmd.index('--gpu-memory-utilization')+1]='0.82'
    cmd[cmd.index('--worker-extension-cls')+1]='buffer17.Buffer'
    cmd[cmd.index('--port')+1]=str(19805+[*LOCK,'v4','v41'].index(model))
    run=RUN.replace('more_probe.py','buffer17.py').replace("'more14'","'buffer17'")
    run=run.replace('{24:0,2:1,21:2}', '{20:0}').replace('(24,2,21)','(20,)')
    run=run.replace('                observed=sites','''                observed=sites
                observed_rows={r['rank']:r for r in closed}
                ok=ok and all(r['output']!=r['ref'] and r['input_sha']==r['restored_sha']==r['before'] and
                              r['reader_sha']==r['original'] and not r['lease'] for r in closed)''')
    run=run.replace("            save(prefix+stage+'-result'", """                for r in closed:
                    o=observed_rows[r['rank']]
                    ok=ok and (r['output']==r['ref']==o['ref'] and r['output']!=o['output'] and
                       r['reader_sha']==o['donor'] and r['before']==o['before']==r['restored_sha'] and
                       r['before']!=r['input_sha'] and not r['lease'])
            save(prefix+stage+'-result'""")
    files.update({'buffer17.py':(D/'buffer17.py').read_bytes(),'launch.json':pack(cmd),'run_window.py':controller(run)})
    return name,files
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
