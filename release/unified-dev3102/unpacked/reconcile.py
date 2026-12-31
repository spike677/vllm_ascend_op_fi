"""W19 offline verifier. Pure standard library. Does not import the wheel or touch devices."""
from pathlib import Path
import base64,configparser,csv,hashlib,io,json,re,shlex,zipfile
root=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(n):return json.loads((root/n).read_bytes())
def check():
    if not __debug__:raise RuntimeError('Run without -O')
    wanted={}
    for line in (root/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        h,k=line.split('  ',1)
        assert re.fullmatch('[a-f0-9]{64}',h) and k not in wanted and not k.startswith(('/','.')) and '..' not in Path(k).parts
        wanted[k]=h
    actual={p.relative_to(root).as_posix():sha(p)for p in root.rglob('*')if p.is_file() and p!=root/'SHA256SUMS'}
    assert actual==wanted,'SHA256SUMS'
    v=read('verification.json')
    b=read('build.json')
    assert not v['qualification_granted']
    assert all(wanted[p]==h for p,h in v['sums'].items())
    w=v['wheel_sha256']
    assert v['commit']==b['commit'] and v['version']=='0.5.0.dev2026123102'
    assert b['wheel']=='demoncatpfi-'+v['version']+'-py3-none-any.whl'
    assert w==b['sha256']==wanted[b['wheel']] and b['clean_builds']==2
    manual=(root/'MANUAL.md').read_text(encoding='utf-8')
    assert "WSHA='"+w+"'" in manual and "WHL="+b["wheel"] in manual
    with zipfile.ZipFile(root/b['wheel'])as z:
        files=z.namelist()
        assert not z.testzip() and len(files)==len(set(files))
        record,=[p for p in files if p.endswith('.dist-info/RECORD')]
        seen=set()
        for path,value,size in csv.reader(io.StringIO(z.read(record).decode('utf-8'))):
            assert path not in seen
            seen.add(path)
            if path==record:
                assert value==size==''
                continue
            data=z.read(path)
            assert int(size)==len(data) and value=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode('ascii').rstrip('=')
        assert set(files)==seen and 'demoncat/runtime/vllm_ascend/worker_extension/__init__.py' in seen
    models=v['models']
    assert {k:a['candidates']for k,a in models.items()}==dict(q4=42,q4_bf16=32,v41=43,muse15_bf16=30,muse15_w8a8=40)
    for name,m in models.items():
        path='models/'+name+'.model.json'
        d=read(path)
        assert m['sha256']==wanted[path] and d['revision']==2 and d['projection']['metadata_policy']=='audit_only'
        assert len(d['layer_roles']['roles'])==18
        assert d['layer_roles']['pcp']['adapters']==['pcp_restore']
        assert {'a5_mxfp8_reduce','a5_int8_reduce'}<=set(d['layer_roles']['roles']['tp_local_quant_sum']['adapters'])
        assert 'a5_dispatch' not in json.dumps(d)
    q=read('models/q4_bf16.model.json')
    assert q['layer_roles']['roles']['projection']['adapters']==['qsa_bf16']
    assert all(f['format']=='BF16' for f in q['projection']['families'])
    c=read('cfe/pfi_aliases.json')
    assert c['version']==v['version'] and c['implementation']==v['implementation']
    assert wanted['cfe/cfe.cnf']==c['cfe_sha256']==v['cfe_sha256']
    ini=configparser.RawConfigParser(strict=True)
    ini.read(root/'cfe/cfe.cnf',encoding='utf-8')
    mapping={row['alias']:row['canonical'] for row in c['aliases']}
    assert hashlib.sha256(json.dumps(c['aliases'],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()=='c60da06df53791cd03432e9e5153a68d0ebecacbd6cbb1b53b547f1c4ff18ef7'
    assert len(c['aliases'])==len(set(mapping.values()))==len({k.lower() for k in mapping})==54
    assert sum(n.startswith('effect.') for n in mapping.values())==8 and set(mapping)==set(ini.sections())
    for name,value in mapping.items():
        assert re.fullmatch('pfi_[a-z0-9_]{1,25}',name) and ini[name]['mechanism']==value
        assert set(ini[name])=={'mechanism','+','?','-'}
        for k,act in zip('+?-',('enable','status','disable')):
            assert shlex.split(ini[name][k])==['../precision_fi/dcatpfi-registry',act,value]
    main=read('checks/cpu.json')
    extra=read('checks/extra.json')
    assert main['wheel']==w and main['commit']==b['commit'] and main['installed']==extra['installed']==v['implementation']
    assert main['tests']==sum(x.get('passed',0)for x in main['groups'].values())>=893
    assert extra['head']==b['commit'] and extra['wheel']==w
    edge=read('checks/edges.json')
    assert edge['wheel']==w and edge['head']==b['commit']and edge['installed']==v['implementation']
    assert not edge['failed']and not edge['skipped'] and edge['counts']==dict(test_layer_axis=8,test_tp_operand=5,test_tp_sum=7,test_replica_routes=6,test_tp_execution=12,test_tp_single=2)
    assert edge['cpu']==sum(edge['counts'].values()) and not set(edge['suites'])&set(extra['suites'])
    groups=[n for group in main['groups'].values()for n in group.get('suites',[])]
    assert len(set(groups))==len(groups) and not set(extra['suites'])&set(groups)
    overlap=set(edge['suites'])&set(groups)
    assert overlap=={'test_tp_execution'} and 'test_tp_execution'in main['groups']['tail']['suites']
    reruns={n:edge['counts'][n]for n in overlap}
    runs=main['tests']+extra['cpu']+edge['cpu']
    assert runs==1036 and runs-sum(reruns.values())==1024==v['totals']['cpu_tests']
    assert extra['cpu']==53 and not any(x[k]for x in (main,extra) for k in ('failed','skipped'))
    for g in main['groups'].values():
        assert not any(g.get(k) for k in ('skipped','failures','errors'))
    guard=read('checks/omissions.json')
    assert len(guard['rejected_omissions'])==38 and guard['test_wheel_sha256']==w
    for prev in ['W10','W11','W13','W14','W15','W16','W17','W18']:
        r=read('checks/install-'+prev+'.json')
        assert r['current']==w and [a['stage']for a in r['checks']]==['empty','clean','uninstalled','prior','upgrade','rollback','removed']

    assert mapping['pfi_sampling_exp_noise']=='sampling.exponential_noise'
    assert mapping['pfi_vision_operand_quant']=='vision.operand_quant'
    host=read('checks/host-proof.json')
    assert (host['unchanged'],host['sections'],host['actions'])==(52,54,162) and not host['field_elf_proven']
    actions=list(csv.DictReader((root/'host-actions.csv').read_text(encoding='utf-8-sig').splitlines()))
    assert len(actions)==162 and {(r['alias'],r['canonical'],r['symbol'],r['argv']) for r in actions}=={(key,val,k,ini[key][k])for key,val in mapping.items()for k in '+?-'}
    standard=read('checks/preflight.json')
    a5=read('checks/a5.json')
    assert len(a5)==3 and len(standard)==6 and len({i['receipt']['image']for i in a5+standard})==9
    for i in standard+a5:
        assert i['launch']['argv'] and i['launch']['env'] and 'VLLM_PLUGINS' not in i['launch']['env']
        path='launch/'+i['receipt']['tag']+'/launch.json'
        assert wanted[path]==i['launch_sha256'] and read(path)==i['launch']
        r=i['receipt']
        assert r['exit_code']==0 and r['removed'] and r['scratch_removed'] and r['read_only']
        assert r['network']=='none' and r['devices']==[] and r['wheel']==w and r['commit']==v['commit']
        for name,m in models.items():assert i['inputs'][name+'.model.json']==m['sha256']
    assert all(t['plans']['q4_bf16']==32 for t in standard)
    for i in standard:
        assert all(i['inputs'][name+'.model.json']==wanted['examples/'+name+'.model.json'] for name in ('standard_w8a8','standard_bf16'))
    for i in a5:
        t=i['report']
        examples={p.split('/')[-1]:h for p,h in wanted.items() if p.startswith('examples/a5/') and p.endswith('.model.json')}
        assert len(examples)==4 and all(t['models'][k]==i['inputs'][k]==h for k,h in examples.items())
        assert not t['hardware'] and t['linux']['actions']==162 and t['linux']['sha256']==c['cfe_sha256']
        assert t['streaming'] and all(r['snapshot_bytes']==0 and r['fields'] and all(
               s['before_sha256']==s['restored_sha256'] for s in r['fields'])for r in t['streaming'])
        for x in t['cycles']:
            assert x['trace']==['enable','status','status','clean'] and x['counts']['hits']>0 and x['counts']['failed']==0
            proof=x['proof']
            assert proof['restored'] and proof['reads']>0 and not proof['hooks']
            assert proof.get('before')==proof.get('after')
            for j in proof.get('journal',[]):assert j['before_sha256']==j['restored_sha256']
        assert all(x['code']=='FUSED_SOURCE_UNEXPOSED' and x['hits']==0 for x in t['blocked'])
        for kind in ('all_to_all_v','all_gather'):
            trials=[x for x in t['cycles'] if x['kind']==kind and x['op']=='moe.expert_overflow']
            assert {x['entry']for x in trials}=={'dcat','registry'}
            for x in trials:
                for z in x['proof']['matched']:
                    assert z['non_self_inverse'] and z['metrics']['changed']==z['metrics']['assigned']-z['metrics']['capacity']>0
    assert sorted(len(t['report']['cycles']) for t in a5)==[88,88,120]
    a35,=[t['report'] for t in a5 if len(t['report']['cycles'])==120]
    for family in ('q4','v41'):
        for transport in ('a5_mxfp8_reduce','a5_int8_reduce'):
            calls=[x for x in a35['cycles'] if x['kind']==family+'_'+transport and x['op']=='comm.allreduce_quant.entry']
            assert len(calls)==2 and {x['entry'] for x in calls}=={'dcat','registry'}
            for x in calls:
                tx,=x['proof']['matched']
                assert tx['model']==family and tx['intact'] and tx['reader'] and tx['changed']>0 and tx['native']!=tx['send']
    f=read('checks/fused.json')
    assert f['wheel']==w and f['image'].startswith('sha256:154016730f23') and not f['hardware']
    assert len(f['cycles'])==40 and {(x['rank'],x['role']) for x in f['cycles']}=={(rank,role)for rank in range(8)for role in ('routing','capacity')}
    for item in f['cycles']:
        t=item['query'];a=t['attempts']
        assert item['clean'] and not item['pins']
        if item['role']=='capacity':
            assert not a['hits'] and t['first_failure']['code']=='FUSED_SOURCE_UNEXPOSED'
        else:
            assert a['hits']==a['consumed']==1 and not (a['failed'] or t['rejected'])
            assert any(x['detail']['metrics']['dispatch']=='fused_mc2' and x['detail']['metrics']['fused_reader']=='cann_mega_moe'
                      for x in t['examples'].values())
    assert {(x['mapping'],x['rank']) for x in f['cycles']}=={(k,r) for r in range(8) for k in ('identity','log2phy','periodic','gated','hidden')}
    assert wanted['august.tsv']=='64d7f28a95682d1b663ae2112557058b1bdeea61d32cf6f9c8eea66bc180c8e3'
    august={int(n):title for n,title in csv.reader((root/'august.tsv').read_text(encoding='utf8').splitlines(),delimiter='\t')}

    assert list(august)==list(range(1,42))
    pip=read('checks/pip.json')
    assert pip['commit']==v['commit'] and pip['wheel']==w and pip['byte_identical'] and pip['temporary_clone_removed']
    initial=read('checks/first-attempts.json')
    assert len(initial)==3
    for key,doc in initial.items():
        assert doc['receipt']['exit_code']==1 and doc['receipt']['scratch_removed'] and doc['receipt']['removed']
        assert doc['launch_sha256']==wanted['launch/'+key+'/launch.json']
    cpu=read('checks/conv2d-msprobe.json')
    assert wanted['launch/cpu601/launch.json']==cpu['launch_sha256']
    assert [t['level'] for t in cpu['levels']]==['L0','L1','mix']
    for result in cpu['levels']:
        assert result['device']=='cpu' and result['wheel']==w and result['B_equals_R'] and result['F_diff']
        assert result['projection']['changed']==3 and result['attempts']['hits']==1 and result['hooks']==0
    for key,d in read('checks/diagnostics.json').items():
        assert not d['accepted'] and d['cleanup']['container_absent'] and d['cleanup']['idle']
        if d['launch_sha256']:assert wanted['launch/'+key+'/launch.json']==d['launch_sha256']
    for name in (p for p in wanted if p.startswith('launch/')):
        doc=read(name)
        assert doc['argv'] and doc['env'] and not doc['env'].get('VLLM_PLUGINS')
    windows=read('checks/windows.json')
    full=[t for t in windows.values() if t['sample']=='service']
    assert set(x['api']for x in full)=={'default','1','2'}
    assert set(x['profile']for x in full)=={'Qwen4-full-W4A8','Muse-1.5-BF16-8-layer'}
    ops=['vision.compute_precision','vision.input_quant','vision.operand_quant','vision.image_previous','vision.spatial_padding']
    for tag,x in windows.items():
        assert x['wheel']==w and x['tag']==tag and x['prefix'] and x['scheduling']=='async'
        assert len(x['pids'])==(1 if x['api']=='default' else int(x['api'])) and x['chat_200']>0
        p='launch/'+tag+'/launch.json'
        assert wanted[p]==x['launch_sha256']
        args=read(p)['argv']
        assert args[:3]==['vllm','serve','/model']
        assert {'--enable-prefix-caching','--async-scheduling','--enforce-eager'}<=set(args)
        assert x['api']==(args[args.index('--api-server-count')+1] if '--api-server-count'in args else 'default')
        clean=x['cleanup']
        assert all(clean[k] for k in ('idle','container_absent','locks_free')) and not clean['sockets'] and not clean['host_ports']
        assert all(m['empty'] and m['healthy'] and m['used']<3150 for m in x['after'].values())
        if x['sample']=='service':
            assert [k['name'] for k in x['cycles']]==(ops if tag.startswith('q')else ops[:-1])
            assert {k['entry'] for k in x['cycles']}=={'host','dcat'}
            assert x['effects']['clean'] and min(x['effects']['changed_scores'])>0
            assert max(k['max_batch']for k in x['cycles'])>=2
        for cycle in x['cycles']:
            assert cycle['name'] in ops and min(cycle['hits'])>0 and cycle['failed']==cycle['rejected']==cycle['hooks']==[0,0]
            assert cycle['reader']==('visual.position_add' if tag.startswith('q')else 'ln_pre')
            assert all(cycle[k] for k in ('prefix_reset','encoder_reset','bytes_verified','clean'))
    facts=read('msprobe/measurement.json')
    assert facts['verification']=='PASS' and facts['wheel']==w and facts['task']=='statistics' and facts['level']=='mix'
    assert len(facts['results'])==len(facts['cold'])==4 and len(facts['other_images'])==4
    assert len(facts['clean_before_first_request'])==2
    assert all(x['prior_hits']==x['hooks']==0 and x['earlier_and_target_equal'] for x in facts['clean_before_first_request'])
    mod='Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0'
    fun='Functional.conv3d.0.forward'
    for items in (facts['results'],[x['result']for x in facts['cold']],[x['result']for x in facts['other_images']]):
        assert {(x['row'],x['rank'])for x in items}=={(i,j)for i in (16,32)for j in (0,1)}
        for x in items:
            assert x['first_module']['name']==mod and x['first_functional']['name']==fun and x['full_target_stats_restored']
            assert x['first_module']['ordinal']==3 and x['first_functional']['ordinal']==2
            assert x['output_cast_proven']
            for name,m in x['tensor'].items():
                changed=name not in ('Module.input','Module.weight','Module.bias') and (x['row']==16 or name not in ('Functional.weight','Functional.bias'))
                assert m['BF']['changed']>0 if changed else m['BF']['same_bytes']
                if name.startswith(('Module.','Functional.')):assert m['BR']['same_bytes'] and not m['BR']['changed']
    for x in facts['results']+[a['result']for a in facts['cold']]:
        assert x['stats_first']==[mod,fun] and min(x['earlier_tensors'].values())>0
    rawhash={k:h for h,k in (s.split('  ',1) for s in (root/'msprobe/raw-sums.txt').read_text().splitlines())}
    layer=read('msprobe/decoder.json')
    ast=read('checks/decoder-scan.json')
    assert layer in ast['facts'] and ast['removed'] and not ast['devices']
    assert not layer['has_input_layernorm'] and 'GatedResidual' in layer['normalization']
    assert ast['image']==next(x for x in standard if x['receipt']['tag']=='q4-a2')['receipt']['image']
    index=list(csv.DictReader((root/'msprobe/PREFILL_INDEX.csv').read_text(encoding='utf-8').splitlines()))
    assert len(index)==len(set(i['path']for i in index))==30
    for line in index:
        arc,=[x for x in facts['archives']if x['archive']==line['archive']]
        prefix='dump/step'+line['raw_step']+'/rank'+line['rank']+'/'
        assert line['request_prefill_index']=='0' and line['path']==line['archive'].split('.')[0]+'/'+prefix
        assert line['dump_sha256']==arc['files'][prefix+'dump.json'] and line['construct_sha256']==arc['files'][prefix+'construct.json']
    for name in ('verify.py','runs.json','MSPROBE_16_32_REPORT.md','measurement.json','PREFILL_INDEX.csv','decoder.json'):
        assert rawhash[name]==wanted['msprobe/'+name]
    for t in facts['archives']:
        z=windows[t['archive'].split('.')[0]]
        assert t['sha256']==z['sha256']==rawhash[t['archive']] and t['wheel']==w
        assert z['launch_sha256']==t['files']['launch.json']
    all_cycles=[k for g in windows.values()for k in g['cycles']]
    t=v['totals']
    assert t['cycles']==len(all_cycles)==len(list(csv.DictReader((root/'cycles.csv').read_text(encoding='utf-8-sig').splitlines())))
    assert t['windows']==len(windows) and t['hits']==sum(sum(k['hits']) for k in all_cycles)
    assert t['chat_200']==sum(z['chat_200'] for z in windows.values())
    cleanup=read('final-cleanup.json')
    assert cleanup['locks_free'] and not cleanup['containers'] and cleanup['port_closed'] and cleanup['removed']
    assert all(a['healthy'] and a['empty'] and a['used']<3150 for a in cleanup['cards'].values())
    if 'zip-smoke.json' in wanted:
        smoke=read('zip-smoke.json')
        assert smoke['wheel']==w and smoke['sections']==54 and smoke['uninstalled'] and smoke['sha256sums_verified']
        assert all(smoke['cfe'][n]['commands']==val['candidates'] for n,val in models.items())
    return dict(verified=True,files=len(wanted),wheel=w,totals=t)
if __name__=='__main__':print(json.dumps(check(),sort_keys=True))
