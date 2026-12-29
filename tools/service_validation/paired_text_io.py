"""Collect one approved Qwen4 text, image or expert entry on an existing dedicated instance.

No service start, admission grant, credential export, resume or automatic retry.
The same directory feeds the independent paired_q4 reviewer.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sysconfig

from dcatpfi_tools import service_dedicated_worker as worker, service_socket
from dcatpfi_tools.b3_public_names import service_public_names as _public_names
from dcatpfi_tools.records import section
from dcatpfi_tools.service_dedicated_gate import check_registrations, read_record
from dcatpfi_tools.service_install import check_owners, installed_files
from fault_injection.b3.service_admission import permit
from fault_injection.b3.service_snapshot_ownership import Owners
from . import paired_cache, paired_commands, paired_images, paired_q4, paired_routes, paired_text, visual_cases
from .archive_protocol import collection_label
from .dedicated_review import require
from .paired_cold_io import _request
from .paired_routes import route_label


def service_public_names():
    return _public_names(model='q4')


def _expert(task):
    return task in ('q4-ep-routes','q4-ep-stack')


def _frames(variant,images):
    bodies=paired_routes.request_bytes(images,name=variant)
    return dict(enumerate(bodies))


def _script(program):
    """Do not take an unrelated dcat from PATH."""
    path=Path(sysconfig.get_path('scripts'))/program
    dist=check_owners()
    matches=[f for f in dist.files or () if f.name==program and Path(f.locate()).resolve()==path]
    require(path.is_file() and not path.is_symlink() and len(matches)==1,'PAIRED_CLI_OWNER')
    record=matches[0].hash
    digest=base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode().rstrip('=')
    require(record and record.mode=='sha256' and record.value==digest,'PAIRED_CLI_RECORD')
    return path


def _write(path,value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,allow_nan=False,sort_keys=True)


class _Local:
    def __init__(self,*,run,installed,expected,variant,public,program):
        self.requested_task=worker.replay(label=True)
        self.task=collection_label(variant) or worker.selected_route(variant) or (
            'q4-combined' if worker.combined() else self.requested_task)
        self.expert=_expert(self.task)
        self.imaged=paired_images.handles(self.task)
        self.image_binding=None
        self.warm=program is None
        require(not (self.expert or self.imaged) or not self.warm,'PAIRED_WARM_SCOPE')
        self.variant=variant
        self.label='cache' if self.warm else route_label(public,program)
        self.run=run
        self.public=public
        self.installed=installed
        self.program=program
        require((worker.dp_text() or collection_label(variant) or self.expert or self.imaged) and worker.paired_layout()==('q4',2)
                and variant in worker.scope() and service_public_names()[public]['internal_name']==variant
                and not os.environ.get('DCAT_CAPABILITY_DEPLOYMENT')
                and installed==installed_files()['sha256'],'PAIRED_SCOPE')
        self.selector=section(public) if program=='dcatpfi-registry' else public
        self.root=worker.environment()
        self.socket=service_socket.address()
        self.node=self.socket.lstat()
        self.view=read_record(self.root/'start-0')
        census=paired_q4.startup([self.view],run=run,installed=installed,expected=expected)
        self.census=census
        self.owners=Owners.bind(census,self.view['identity'])
        self.port=census['port']
        require(0<self.port<65536 and self.port not in (8181,8182),'PAIRED_PRIVATE_PORT')
        self.out=self.root/'text-checks'
        self.claimed=False
        self._check()

    def _same(self):
        require(worker.environment()==self.root and service_socket.address()==self.socket
                and os.path.samestat(self.node,self.socket.lstat())
                and read_record(self.root/'start-0')==self.view,'PAIRED_INSTANCE_DRIFT')

    def _check(self):
        self._same()
        check_registrations(self.root,[0])
        require(worker.replay(label=True)==self.requested_task
                and worker.paired_layout()==('q4',2) and self.variant in worker.scope()
                and read_record(self.root/'open')['run']==self.run
                and not any((self.root/k).exists() for k in ('isolated','hold'))
                and (not self.warm or not (self.root/'permit.json').exists()),'PAIRED_GATE')

    def _save(self,tag,value):
        _write(self.out/(tag+'.json'),value)

    def doc(self,tag):
        return read_record(self.out/(tag+'.json'))

    def started(self,label):
        return (self.out/(label+'.json')).exists() or any(self.out.glob(label+'-*'))

    def _commands(self):
        # Pin the actual output of this installation, including the literal
        # no-argument ELF expansion. Never re-export after a partial attempt.
        directory=self.out/'field'
        if not directory.exists():
            argv=['dcatpfi-registry','export-cfe','--paired-field','--output',str(directory)]
            result=subprocess.run([str(_script(argv[0])),*argv[1:]],cwd=self.out,
                                  stdin=subprocess.DEVNULL,capture_output=True,timeout=90)
            self._save('field-command',dict(argv=argv,exit=result.returncode))
            require(result.returncode==0,'PAIRED_EXPORT')
        require(directory.resolve()==directory and self.doc('field-command')==dict(
            argv=['dcatpfi-registry','export-cfe','--paired-field','--output',str(directory)],exit=0),
            'PAIRED_EXPORT_DRIFT')
        plans=paired_commands.commands.records(set(service_public_names()))
        parsed=paired_commands.read(directory,installed=self.installed,records=plans)
        row,=[r for r in plans if r['public']==self.public]
        if self.expert:
            # A historical single-layer witness cannot authorize today's
            # multi-layer command, even when both use the same public name.
            _,expected=paired_routes.commands(self.variant,self.public,self.program,api=self.view)
            actual=parsed[self.public] if self.program=='dcatpfi-registry' else row['dcat']
            require(actual['enable']==expected['open'],'PAIRED_EXPERT_EXPORT_SCOPE')
        elif self.imaged:
            require(row==self.image_binding.row,'PAIRED_IMAGE_EXPORT')
        return parsed[self.public] if self.program=='dcatpfi-registry' else row['dcat']

    def _grant(self):
        # The ordinary controller revalidates this at enable. Never require
        # renewal during query, rollback, disable or idle reconciliation.
        d=self.doc('permit-scope')
        for rank in self.owners.members:
            witness=d['targets'][self.variant][str(rank)]
            require(permit(self.variant,witness,rank,self.owners.members,d['boots'])==d['sha256'],
                    'PAIRED_GRANT_DRIFT')

    def isolate(self):
        if self.claimed:
            self._same()
            try:
                _write(self.root/'isolated',dict(api=0,run=self.run,reason='PAIRED_TRIAL_FAILED'))
            except FileExistsError:
                pass

    @contextmanager
    def collect(self):
        # Separate from the controller lease. A crashed collector leaves a
        # checkpoint which cannot be reclaimed by a fresh invocation.
        self.out.mkdir(mode=0o700,exist_ok=True)
        require(self.out.resolve()==self.out,'PAIRED_OUTPUT')
        lock=self.out/'in-progress'
        _write(lock,dict(label=self.label,run=self.run))
        try:
            self._check()
            require(not self.started(self.label),'PAIRED_ALREADY_COLLECTED')
            if not self.started('startup'):
                self._save('startup',[self.view])
            require(self.doc('startup')==[self.view],'PAIRED_STARTUP_DRIFT')
            if not self.warm:
                pair=paired_text.field_views(self.doc,[self.view],self.variant)
                from fault_injection.b3.service_admission import _unique
                with (self.root/'permit.json').open('rb') as stream:
                    raw=stream.read(65537)
                require(0<len(raw)<=65536,'PAIRED_GRANT_BYTES')
                grant=dict(json.loads(raw,object_pairs_hook=_unique),sha256=hashlib.sha256(raw).hexdigest())
                if self.expert:
                    # The two producer tasks share names with ordinary QSA.
                    # Check the live dispatch, four local witnesses and permit
                    # before even listing the catalogue or issuing requests.
                    require(paired_q4.stack_scope(pair,self.variant)==(self.task=='q4-ep-stack'),
                            'PAIRED_EXPERT_TARGET')
                    paired_q4.check_route_permit(pair,self.census,self.variant,grant,wire=raw)
                elif self.imaged:
                    plans=paired_commands.commands.records(set(service_public_names()))
                    row,=[r for r in plans if r['internal']==self.variant and r['public']==self.public]
                    self.image_binding=paired_images.bind(self.view,self.census,self.owners,row,grant,wire=raw)
                else:
                    paired_text.bindings(pair,self.owners,self.variant,grant,wire=raw)
                if not self.started('permit-wire'):
                    self._save('permit-wire',dict(text=raw.decode('utf-8')))
                require(paired_q4.grant_bytes(self.doc)==raw,'PAIRED_GRANT_DRIFT')
                if self.expert or self.imaged:
                    images=visual_cases.images()
                    self.frames=_frames(self.variant if self.expert or self.task=='q4-combined' else None,images)
                    if not self.started('route-images'):
                        self._save('route-images',images)
                    require(self.doc('route-images')==images,'PAIRED_IMAGE_DRIFT')
                if not self.started('permit-scope'):
                    self._save('permit-scope',grant)
                require(self.doc('permit-scope')==grant,'PAIRED_GRANT_DRIFT')
                self._grant()
                self.actions=self._commands()
                if not self.started('catalogue'):
                    self.command('catalogue',['dcat','list'])
            self.claimed=True
            yield self
            self._check()
        except BaseException:
            self.isolate()
            raise
        finally:
            lock.unlink()

    def status(self,tag):
        self._check()
        self._save(tag,service_socket.call('status',{}))
        self._check()

    idle=status

    def command(self,tag,argv):
        self._check()
        program,verb,*tail=argv
        if verb=='list':
            require(argv==['dcat','list'] and tag==('cache-discovery' if self.warm else 'catalogue'),
                    'PAIRED_LIST')
        else:
            verbs=('show','enable','status','disable') if self.program=='dcatpfi-registry' else (
                'show','inject','query','clean')
            require(not self.warm and program==self.program and verb in verbs
                    and tail[:1]==[self.selector] and tag.startswith(self.label+'-')
                    and (verb!='show' or tail==[self.selector]),'PAIRED_VERB')
            if verb!='show':
                action={'inject':'enable','query':'status','clean':'disable'}.get(verb,verb)
                require(argv==self.actions[action],'PAIRED_CFE_ACTION')
            if verb in ('enable','inject'):
                self._grant()
                require(self._commands()==self.actions,'PAIRED_EXPORT_DRIFT')
        script=_script(program)
        ops=self.out/(tag+'-ops')
        ops.mkdir(mode=0o700)
        _write(ops/'intent',dict(argv=argv,program=str(script),run=self.run))
        result=subprocess.run([str(script),*argv[1:]],stdin=subprocess.DEVNULL,
            capture_output=True,timeout=660,cwd=ops,env=dict(os.environ,DCAT_B3_OPERATIONS=str(ops)))
        self._save(tag+'-command',dict(argv=argv,exit=result.returncode))
        paths=[Path(line[10:].decode()) for line in result.stdout.splitlines() if line.startswith(b'JSON_FILE=')]
        require(len(paths)==1 and paths[0].resolve()==paths[0] and paths[0].parent==ops
                and paths[0].suffix=='.json' and list(ops.glob('*.json'))==paths,'PAIRED_CLI_RECEIPT')
        record=read_record(paths[0])
        self._save(tag,record)
        require(record.get('model_release')==self.view.get('model_release'),'PAIRED_COMMAND_RELEASE')
        self._check()

    def infer(self,tag,path,requests):
        self._check()
        inputs=(self.frames if self.expert or self.imaged else paired_cache._warm_inputs() if self.warm else
                paired_text.bodies(self.variant,True))
        require(path==visual_cases.ENDPOINT and requests and tag.startswith(self.label+'-')
                and len({i for i,_ in requests})==len(requests)
                and all(i>=0 and inputs[i]==b for i,b in requests),'PAIRED_INPUT')
        self._save(tag+'-submit',[dict(index=i,sha256=hashlib.sha256(b).hexdigest()) for i,b in requests])

        def submit(item):
            i,body=item
            raw=_request(self.port,body)
            with (self.out/f'{tag}-{i}.raw').open('xb') as f:
                f.write(raw)
            answer=json.loads(raw)
            ids,text,reason=visual_cases.choice(answer,paired_text.length_for(self.variant))
            return dict(index=i,input_sha256=hashlib.sha256(body).hexdigest(),
                        response=answer,tokens=ids,text=text,reasoning=reason)

        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            self._save(tag,list(pool.map(submit,requests)))
        self._check()


def run_one(options,cfg,*,run,installed,public,program):
    """One explicit installed command path. None selects unarmed GDN decode alone."""
    from fault_injection.b3.service_cache_replica import ALIAS_NAME
    variant=service_public_names()[public]['internal_name']
    require(program is not None or variant==ALIAS_NAME,'PAIRED_WARM_SCOPE')
    settings=dict(run=run,installed=installed,expected=paired_q4.configuration(options,cfg))
    with _Local(**settings,variant=variant,public=public,program=program).collect() as io:
        if program is None:
            return paired_cache.before_permit(io,**settings)
        execute=paired_routes.execute_entry if io.expert or io.imaged else paired_text.execute_entry
        return execute(io,**settings,variant=variant,public=public,program=program)

def replay(directory,*,run,installed,expected,variant,public,records):
    """Reconcile raw CLI files, literals, request hashes and responses for both entries."""
    folder=Path(directory)
    require(not (folder/'in-progress').exists(),'PAIRED_COLLECTION_INCOMPLETE')
    actions=paired_commands.read(folder/'field',installed=installed,records=records)[public]
    row,=[r for r in records if r['public']==public]
    require(row['internal']==variant,'PAIRED_REPLAY_VARIANT')
    def doc(k):
        return read_record(folder/(k+'.json'))
    def command(tag):
        ops=folder/(tag+'-ops')
        intent=read_record(ops/'intent')
        receipt=doc(tag+'-command')
        files=list(ops.glob('*.json'))
        require(intent['run']==run and intent['argv']==receipt['argv']
                and Path(intent['program']).name==receipt['argv'][0]
                and len(files)==1 and read_record(files[0])==doc(tag)
                and doc(tag).get('model_release')==doc('startup')[0].get('model_release')
                and doc(tag)['exit_code']==receipt['exit']==0,'PAIRED_REPLAY_CLI')
        return receipt['argv']
    def check(tag):
        responses=doc(tag)
        require(doc(tag+'-submit')==[dict(index=s['index'],sha256=s['input_sha256']) for s in responses]
                and all(read_record(folder/(tag+'-'+str(s['index'])+'.raw'))==s['response']
                        for s in responses),'PAIRED_REPLAY_HTTP')
    require(command('catalogue')==['dcat','list'],'PAIRED_REPLAY_CATALOGUE')
    if paired_text.field_views(doc,doc('startup'),variant)!=doc('startup'):
        require(command('cache-discovery')==['dcat','list'],'PAIRED_REPLAY_GDN')
        for k in ('cache-warmup','cache-decode'):
            check(k)
    expert=_expert(row['task'])
    if expert:
        require(paired_q4.stack_scope(doc('startup'),variant)==(row['task']=='q4-ep-stack'),
                'PAIRED_EXPERT_TARGET')
        _frames(variant,doc('route-images'))
    case=None
    if paired_images.handles(row['task']):
        apis=doc('startup')
        census=paired_q4.startup(apis,run=run,installed=installed,expected=expected)
        owners=Owners.bind(census,apis[0]['identity'])
        case=paired_images.bind(apis[0],census,owners,row,doc('permit-scope'),
                                wire=doc('permit-wire')['text'].encode())
        waves=paired_images.waves(row['task'],variant)
        refs=paired_images.references(variant,waves)
    else:
        waves=paired_routes._waves(variant) if expert else visual_cases.text_waves(variant)
        refs=paired_routes.shared_waves(variant,waves) if expert else []
    for program,argv in (('dcat',row['dcat']),('dcatpfi-registry',actions)):
        prefix=route_label(public,program)+'-'
        require(command(prefix+'show')==[program,'show',argv['enable'][2]],'PAIRED_REPLAY_SHOW')
        require(command(prefix+'open')==argv['enable']
                and command(prefix+'clean')==argv['disable'],'PAIRED_REPLAY_ACTION')
        for i in range(len(waves)):
            require(command(prefix+'query-'+str(i))==argv['status'],'PAIRED_REPLAY_QUERY')
            if i in refs:
                for key in ('base','restored'):
                    check(prefix+'shared-'+key+'-'+str(i))
            if not (expert or case) or not i:
                for key in ('base','restored'):
                    check(prefix+('paired-'+key+'-'+str(i) if i else key))
            check(prefix+'wave-'+str(i))
    result=paired_q4.review(doc,run=run,installed=installed,expected=expected,variant=variant,public=public,
                            weight_layers=case.layers if case else None,
                            combined=case if case and case.combined else None)
    if case:
        for cycle in result['cycles']:
            case.replay(doc,cycle['program'],cycle,owners)
        first,second=(cycle['requests'] for cycle in result['cycles'])
        require(first['request_sha256']==second['request_sha256'] and
                set(first['response_ids']).isdisjoint(second['response_ids']),'PAIRED_REUSED_RESPONSE')
    return dict(result,task=row['task'],alias=row['alias'],public=public,variant=variant,
                cfe_sha256=doc('field/commands')['cfe_sha256'],raw_verified=True)
