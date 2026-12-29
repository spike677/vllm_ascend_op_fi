"""Cross-check a reviewed blue image exercise against the literal paired export.

This does not relabel the original service, its command line or the field ELF.
The single-frontend, TP1-on-each-side archives and their grants remain separate.
"""
from hashlib import sha256
import json
from pathlib import Path

from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_snapshot_ownership import Owners
from . import paired_images,paired_commands,paired_routes,visual_cases
from .dedicated_review import require
from .qsa_producer_review import _archive


def digest(data):
    return sha256(data).hexdigest()


def replay(folder,source,exports):
    raw=(Path(folder)/'evidence.tar.gz').read_bytes()
    reviewed=Path(source).read_bytes()
    original=json.loads(reviewed)
    require(not original['qualification_granted'] and original['archive']==digest(raw),'BLUE_IMAGE_ARCHIVE')
    with _archive(raw) as tg:
        require(len(tg.getnames())==len(set(tg.getnames())) and
                all(item.isfile() or item.isdir() for item in tg),'BLUE_IMAGE_FILES')
        def read(key):
            return tg.extractfile(key).read()
        def json_file(key):
            return json.loads(read(key))
        def doc(name):
            return json_file('device/'+name+'.json')
        for part,index in (('device','files.json'),('check','files.json'),('in','inputs.json')):
            entries=json_file(part+'/'+index)
            require(all(digest(read(part+'/'+path))==h for path,h in entries.items()),'BLUE_IMAGE_FILE')
        profile=json_file('in/profile.json')
        build=json_file('in/build.json')
        task=profile.get('protocol','visual')
        require(build['sha256']==original['wheel']==digest(read('in/'+build['wheel']))
                and profile['model']=='q4' and profile['api_count']==1 and task in paired_images.SCOPES
                and doc('state')['phase']=='FINISHED' and doc('state')['devices_used']
                and not doc('state')['qualification_granted']
                and doc('state')['inputs']==digest(read('in/inputs.json'))
                and doc('release')['removed'] is True and doc('release')['exit']==0,'BLUE_IMAGE_BUILD')
        export,=[x for x in exports if x['task']==task]
        data=export['literal'].encode()
        rows=export['commands']
        require(digest(data)==export['cfe_sha256'],'BLUE_IMAGE_CFE')
        paired_commands.actions(data,rows)
        view,=doc('startup')
        census=merge_views([view])
        owners=Owners.bind(census,view['identity'])
        grant=doc('permit-scope')
        require(all(len(tp)==1 for tp in owners.tp) and len(owners.tp)==2 and
                all(x['capacity']==8 for x in view['identity']),'BLUE_IMAGE_TOPOLOGY')
        api=json_file('check/precheck.json')
        model=api['argv'][api['argv'].index('--served-model-name')+1]
        require(model=='acceptance','BLUE_IMAGE_ALIAS')
        bodies=[json.dumps(visual_cases.request(x,4),sort_keys=True).encode()
                for x in json_file('in/images.json')]
        require(len(set(bodies))==len(bodies)==7,'BLUE_IMAGE_INPUTS')
        subset=set(grant['targets'])
        planned={row['internal'] for row in rows}
        if 'exercise' in profile:
            planned=set(visual_cases.direct_targets(task,sorted(planned),profile['exercise']))
        require(subset==planned and len(original['cycles'])==doc('release')['completed']==2*len(subset)
                and {c['variant'] for c in original['cycles']}==subset,'BLUE_IMAGE_SCOPE')
        bundle=dict(source=Path(source).name,review_sha256=digest(reviewed),task=task,run=owners.service,
                    archive=original['archive'],wheel=original['wheel'],cfe_sha256=digest(data),
                    same_installation=all(v['software']['sha256']==export['implementation'] for v in view['identity']),
                    manifest=digest(read('device/files.json')),tp=owners.tp,ep=owners.ep,
                    api_count=1,capacity=8,field_elf_proven=False,qualification_granted=False,
                    field_hardware=False,cycles=[])
        seen=set()
        for rec in original['cycles']:
            name=rec['variant']
            row,=[r for r in rows if r['internal']==name and r['public']==rec['public']]
            binding=paired_images.bind(view,census,owners,row,grant)
            summary=cycle(doc,binding,rec,bodies,seen,owners)
            bundle['cycles'].append(summary)
        require(len({s['generation'] for s in bundle['cycles']})==2*len(subset) and
                { (s['internal'],s['program']) for s in bundle['cycles']}==
                {(n,pr) for n in subset for pr in ('dcat','dcatpfi-registry')},'BLUE_IMAGE_PAIR')
        return bundle


def cycle(doc,binding,rec,bodies,seen,owners):
    task,name=binding.row['task'],rec['variant']
    program=rec['program']
    label,_=binding.commands(program)
    binding.verify_commands(doc,program,rec)
    result=doc(label+'-result')
    require(result['audit'] and rec['states_restored'] and not rec['qualification_granted']
            and result['name']==name and result['owner']==doc(label+'-open')['active_key'],
            'BLUE_IMAGE_OWNER')
    samples=paired_images.waves(task)
    refs=result.get('shared_reference_waves',[])
    require(not refs or refs==paired_images.references(name,samples),'BLUE_IMAGE_CONTROLS')
    requests=[('wave-'+str(i),wave) for i,wave in enumerate(samples)]
    for phase in ('base','restored'):
        requests.append((phase,samples[0]))
        requests.extend((f'shared-{phase}-{i}',samples[i]) for i in refs)
    for suffix,indices in requests:
        paired_routes.check_responses(doc(label+'-'+suffix),indices,bodies,seen,model='acceptance')
    rec['requests']=dict(shared_reference_waves=refs)
    proof=dict(internal=name,public=rec['public'],program=program,generation=rec['generation'],
               commands=len(samples)+3,version=rec.get('version'),target_filter=binding.row['target_filter'],
               submitted=sum(map(len,samples)),readers=rec['images'] if binding.visual else rec['readers'],
               hits=rec['hits'],states_restored=True,restored_equal=rec['restored_equal'])
    if binding.visual:
        proof['image_delivery']=paired_images.image_reads(doc,label,samples,owners,name)
    elif rec['producer_mode']=='shared_int8':
        paired_images.join_shared(doc,label,rec)
        proof['joint_by_worker']=[w['joint_by_owner'] for w in rec['waves']]
        proof['matched_effect']=rec['matched_effect']
    return proof
