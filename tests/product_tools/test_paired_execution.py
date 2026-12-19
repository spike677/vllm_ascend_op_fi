"""The four-member route transport is tested without issuing a live permit."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch, Mock
import unittest

from fault_injection.b3.service_expert_binding import ROUTE_NAMES
from tools.service_validation import paired_routes as routes
import test_paired_route_receipts as receipts


class Field(unittest.TestCase):
    def setUp(self):
        self.fixture=receipts.Replay()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.api=self.fixture.apis[0]
        self.permit=dict(self.fixture.scope([self.api]),sha256='a'*64)
        self.name=ROUTE_NAMES[0]
        self.public='moe.expert_overflow'
        self.program='dcatpfi-registry'
        self.run=self.api['frontend']['run']
        self.key=dict(key=[self.run,'owner',4,self.name],owner='owner',name=self.name)
        self.label,self.argv=routes.commands(self.name,self.public,self.program)
        self.docs={'startup':[self.api],'permit-scope':self.permit,
                   'catalogue-command':dict(exit=0,argv=['dcat','list'])}
        self.docs['catalogue']=self.listing('list')
        import base64,hashlib
        images=[b'\x89PNG\r\n\x1a\n'+bytes([i]) for i in range(7)]
        self.docs['route-images']=[dict(base64=base64.b64encode(b).decode(),
                                      sha256=hashlib.sha256(b).hexdigest()) for b in images]

    def listing(self,verb):
        from fault_injection.b3.service_catalogue import CONTRACTS
        spec=CONTRACTS[self.name]
        listing=verb=='list'
        rows=[]
        discovery={}
        for record in self.api['sites']:
            site=record['sites'][self.name]
            dispatch=site['dispatch']
            discovery[str(record['rank'])]=deepcopy(site)
            recipe=dict(name=self.name,role=spec.role.key,semantic_version=spec.version,
                        reader_bindings=dispatch['readers'],routing_reader=dispatch['routing_reader'])
            item=dict(supported=True,recipe=deepcopy(recipe),owner='owner',report=dict(
                pending_join=False,first_failure=None,rejected=0,recovery_required=False,
                open_step=False,pins=15,idle=False,attempts=dict(failed=0)))
            value=dict(recipes={self.name:item}) if listing else item
            rows.append(dict(ok=True,rank=record['rank'],value=value))
        return dict(service=self.run,identity=deepcopy(self.api['identity']),
                    public_name=None if listing else self.public,
                    command=dict(verb=verb),public_catalogue={self.public:dict(internal_name=self.name)},
                    sites={self.name:dict(discovery=discovery,permit=self.permit['sha256'])},
                    ranks=rows,active_key=self.key if verb=='query' else None,
                    inflight=0,exit_code=0,qualification_granted=False)

    def test_catalogue_not_list_alone(self):
        def check():
            routes.check_catalogue(self.docs.__getitem__,self.api,self.permit,self.name,self.public)
        check()
        self.assertEqual(self.argv['query'][1],'status')
        self.assertEqual(self.argv['clean'][1],'disable')
        for case in ('missing','boot','stale','selector','program'):
            entry=self.docs['catalogue']=self.listing('list')
            if case=='missing':
                entry['ranks'].pop()
            elif case=='boot':
                entry['identity'][3]['boot']='stale'
            elif case=='stale':
                entry['sites'][self.name]['discovery']['19']['ticket']='foreign'
            elif case=='selector':
                value=entry['ranks'][2]['value']['recipes'][self.name]['recipe']
                value['routing_reader']['replacement']='router_logits'
            else:
                self.docs['catalogue-command']['argv']=['dcat','show']
            with self.subTest(case=case),self.assertRaises(ValueError):
                check()

    def test_compare_clean(self):
        def check(status):
            routes.check_active(status,self.api,self.key)
        check(self.listing('query'))
        for change in ('generation','report','foreign','lost','inflight','rank'):
            reply=self.listing('query')
            if change=='generation':
                reply['active_key']=dict(self.key,key=[self.run,'owner',5,self.name])
            elif change=='report':
                reply['ranks'][3]['value']['report']['open_step']=True
            elif change=='foreign':
                reply['ranks'][2]['value']['owner']='foreign'
            elif change=='lost':
                reply=dict(exit_code=5,status_unknown=True)
            elif change=='inflight':
                reply['inflight']=1
            else:
                reply['ranks'][3]['rank']=19
            with self.subTest(change=change),self.assertRaises(ValueError):
                check(reply)

    def test_reconcile_each_invocation(self):
        for program in ('dcat',self.program):
            label,argv=routes.commands(self.name,self.public,program)
            for verb,phase in [('show','show'),('inject','open'),('query','query-0'),('clean','clean')]:
                tag=label+'-'+phase
                self.docs[tag+'-command']=dict(argv=argv[phase.split('-')[0]],exit=0)
                entry=self.docs[tag]=self.listing(verb)
                entry['command'].update(layers=None,name=self.public,
                      module_glob=argv['open'][-1] if verb=='inject' else None)
                if verb=='inject':
                    entry['active_key']=self.key
            def replay():
                return routes.replay_entry(self.docs.__getitem__,self.api,self.permit,
                                           self.name,self.public,program,1)
            self.assertEqual(replay()['verified_members'],[15,7,19,11])
            self.docs[label+'-query-0-command']['argv'][-1]='wrong'
            with self.assertRaisesRegex(ValueError,'ROUTE_COMMAND'):
                replay()

    def infer(self,label,endpoint,payloads):
        import hashlib,json
        self.assertEqual(endpoint,'/v1/chat/completions')
        results=[]
        for i,raw in payloads:
            data=json.loads(raw)
            self.assertEqual(data['model'],'Qwen4-35B-A3B')
            response=dict(id=label+'-'+str(i),object='chat.completion',model=data['model'],
                    usage=dict(prompt_tokens=101,completion_tokens=4,total_tokens=105),
                    choices=[dict(index=0,token_ids=[1,2,3,4],message=dict(content='ok'))])
            results.append(dict(input_sha256=hashlib.sha256(raw).hexdigest(),index=i,
                                tokens=[1,2,3,4],text='ok',reasoning='',response=response))
        self.docs[label]=results

    def test_deployment_inputs(self):
        from tools.service_validation.visual_cases import cases
        bodies=routes.request_bytes(self.docs['route-images'])
        waves=cases(False)
        tags=['base','wave-0','wave-1','wave-2','wave-3','restored']
        for tag,indices in zip(tags,[waves[0],*waves,waves[0]],strict=True):
            self.infer('run-'+tag,'/v1/chat/completions',[(i,bodies[i]) for i in indices])
        def proof():
            return routes.check_requests(self.docs.__getitem__,'run')
        self.assertEqual(len(proof()['response_ids']),9)
        old=deepcopy(self.docs['run-restored'][0])
        for fault in ('alias','replay','answer','input','usage'):
            bad=deepcopy(old)
            self.docs['run-restored'][0]=bad
            reply=bad['response']
            if fault=='alias':
                reply['model']='acceptance'
            elif fault=='replay':
                reply['id']='run-base-0'
            elif fault=='answer':
                bad['text']='changed'
            elif fault=='input':
                bad['input_sha256']='a'*64
            else:
                reply['usage']['total_tokens']=17
            with self.subTest(fault=fault),self.assertRaisesRegex(ValueError,'ROUTE_COMPLETION'):
                proof()

    def transport(self):
        history=[]
        def invoke(tag,argv):
            history.append(argv[1])
            self.docs[tag+'-command']=dict(argv=argv,exit=0)
            verb=dict(enable='inject',status='query',disable='clean').get(argv[1],argv[1])
            self.docs[tag]=self.listing(verb)
            if verb=='inject':
                self.docs[tag]['active_key']=self.key
        def idle(tag):
            state=self.listing('idle')
            for worker in state['ranks']:
                worker['value']=dict(owner=None,report=dict(idle=True,pins=0))
            self.docs[tag]=state
        def status(tag):
            self.docs[tag]=self.listing('query')
        return SimpleNamespace(command=invoke,history=history,doc=self.docs.__getitem__,
            idle=idle,started=Mock(return_value=False),status=status,isolate=Mock(),infer=Mock(side_effect=self.infer))

    def test_no_command_retry_or_foreign_clean(self):
        self.permit['expires']=2**40
        for fault in ('none','failed_request','stale','expired','owned','lost'):
            ops=self.transport()
            record=ops.command
            if fault=='failed_request':
                def failure(tag,path,payload):
                    if tag.endswith('-base'):
                        return self.infer(tag,path,payload)
                    raise ValueError('REQUEST')
                ops.infer.side_effect=failure
            if fault=='expired':
                self.permit['expires']=1
            else:
                self.permit['expires']=2**40
            if fault=='owned':
                ops.started.return_value=True
            if fault=='stale':
                ops.status=lambda label:self.docs.update({label:dict(exit_code=5,status_unknown=True)})
            if fault=='lost':
                def lost(tag,argv):
                    record(tag,argv)
                    if argv[1]=='enable':
                        raise TimeoutError('UNKNOWN')
                ops.command=lost
            with self.subTest(fault=fault),patch.object(routes.paired,'startup',return_value=self.fixture.census), \
                 patch.object(routes.paired,'check_route_permit'),patch.object(routes.paired,'cycle',return_value='replayed'), \
                 patch('tools.service_validation.dedicated_review.switch'):
                def run():
                    return routes.execute_entry(ops,run=self.run,installed='b'*64,expected={},
                        variant=self.name,public=self.public,program=self.program)
                if fault=='none':
                    self.assertEqual(run(),'replayed')
                    ops.isolate.assert_not_called()
                    self.assertEqual(ops.history,['show','enable','status','status','status','status','disable'])
                else:
                    with self.assertRaises((ValueError,TimeoutError)):
                        run()
                    ops.isolate.assert_called_once()
                    self.assertEqual(ops.history.count('disable'),int(fault=='failed_request'))
                    self.assertEqual(ops.history.count('enable'),int(fault not in ('expired','owned')))
