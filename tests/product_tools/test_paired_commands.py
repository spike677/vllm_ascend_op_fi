"""Installed action grammar and real scope gate. No Worker or service launch."""
import asyncio
from contextlib import redirect_stdout, redirect_stderr
from collections import Counter
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from dcatpfi_tools import b3_public_names as names, service_entry, service_socket
from dcatpfi_tools import service_paired_commands as commands, service_dedicated as dedicated
from dcatpfi_tools.service_dedicated_worker import scope
from tools.service_validation import paired_commands as checks
import test_paired_q4 as paired

TASKS=('visual','q4-ep-stack','q4-ep-routes','q4-dp-queries','q4-dp-persistent','q4-dp-scales',
       'q4-dp-text','q4-dp-cache','q4-dp-roles','q4-dp-head','q4-dp-attention','q4-dp-sum',
       names.RESIDENT_CODES,names.RESIDENT_SCALES)


def environment(task):
    return dict(DCAT_DEDICATED_TASK=task,DCAT_DISCOVERY_RUN_ID='c'*32,
                DCAT_SERVICE_PROFILE='q4',DCAT_DEDICATED_DP='isolated-q4-2x2',
                DCAT_DP_WEIGHT_LAYERS='3' if task=='q4-dp-persistent' else '',
                DCAT_DEDICATED_RECOVERY='RESTART_REQUIRED' if task in (
                    names.RESIDENT_CODES,names.RESIDENT_SCALES) else '')


def bound(task):
    if task in (names.RESIDENT_CODES,names.RESIDENT_SCALES):
        return commands.records({names.resident_entry(task)[0]},resident_task=task)
    return commands.records(set(names.service_public_names(model='q4')))


def invoke(argv):
    stream=io.StringIO()
    with patch.object(sys,'argv',argv),redirect_stdout(stream):
        code={'dcat':service_entry.dcat,'dcatpfi-registry':service_entry.registry}[argv[0]]()
    return code,stream.getvalue()


def call(argv):
    code,out=invoke(argv)
    path,=[Path(l[10:]) for l in out.splitlines() if l.startswith('JSON_FILE=')]
    receipt=json.loads(path.read_bytes())
    assert receipt['exit_code']==code
    return receipt


def point(view):
    census=view.check(view.apis)
    api=view.apis[0]
    local=NS(front=api['frontend'],members=tuple(api['members']),identity=api['identity'],
             groups=census['tp'],boots={str(r['rank']):r['boot'] for r in api['identity']})
    return dedicated.PairedControl(NS(index=0,local=local),census)


class Commands(unittest.TestCase):
    def setUp(self):
        root=self.root=Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ,DCAT_B3_OPERATIONS=str(root/'ops')))
        for k in ('DCAT_SERVICE_MEASURE','DCAT_TP_PROFILE','DCAT_CAPABILITY_DEPLOYMENT',
                  'DCAT_B3_URL','DCAT_QUANT_SAMPLE'):
            os.environ.pop(k,None)
        self.enterContext(patch('dcatpfi_tools.service_install.check_owners'))
        self.enterContext(patch.object(commands,'installed_files',
                                       return_value=dict(version='test',sha256='b'*64)))
        self.view=paired.Deployment()
        self.addCleanup(self.view.doCleanups)
        asyncio.run(self.view.asyncSetUp())

    def test_all_actions(self):
        scopes={}
        actions=wrong=0
        for task in TASKS:
            with self.subTest(task=task),patch.dict(os.environ,environment(task)):
                rows=bound(task)
                scopes[task]=rows
                self.assertEqual(set(scope()),{r['internal'] for r in rows})
                out=self.root/task
                export=['dcatpfi-registry','export-cfe','--paired-field','--output',str(out)]
                rc,raw=invoke(export)
                self.assertEqual(rc,0)
                self.assertFalse(json.loads(raw)['field_elf_proven'])
                cfe=checks.read(out,installed='b'*64,records=rows)
                with redirect_stderr(io.StringIO()):
                    self.assertEqual(invoke(export)[0],4)
                ctl=point(self.view)
                for item in rows:
                    active=dict(owner='probe',key=[ctl.service,'probe',1,item['internal']],name=item['internal'])
                    seen=[]
                    async def stop(controller,op,payload):
                        seen.append((op,payload))
                        if op=='status':
                            return dict(exit_code=0,active_key=active,identity=ctl.identity,
                                ranks=[dict(rank=i,value=dict(owner='probe',recipe=dict(
                                    name=item['internal'],recovery=item['recovery'],**item['operation'])))
                                       for i in ctl.members])
                        # No fictional successful injection. Stop after scope validation.
                        return dict(exit_code=4,code='STOP_BEFORE_ADMISSION',state_unchanged=True)

                    def request(op,payload):
                        return asyncio.run(ctl.command(op,payload))
                    with patch.object(dedicated.Controller,'command',stop),patch.object(service_socket,'call',request):
                        for table in (cfe[item['public']],item['dcat']):
                            receipt=call(table['enable'])
                            self.assertEqual(receipt['code'],'STOP_BEFORE_ADMISSION')
                            self.assertEqual(seen[-1][0],'enable')
                            self.assertEqual(seen[-1][1].get('target_filter',{}),item['target_filter'])
                            self.assertEqual(seen[-1][1]['name'],item['internal'])
                            offset=len(seen)
                            reply=call(table['status'])
                            self.assertEqual(seen[offset:],[('status',{})])
                            self.assertEqual(reply['active_key'],active)
                            self.assertEqual(reply['public_name'],item['public'])
                            self.assertEqual(call(table['disable'])['code'],'STOP_BEFORE_ADMISSION')
                            self.assertEqual(seen[offset+1:],[('status',{}),('clean',dict(expected=active))])
                            actions+=3
                        if item['target_filter']:
                            rejected=call(item['registry']['enable'][:3]+['--module-glob','*.wrong'])
                            self.assertEqual(rejected['exit_code'],4)
                            self.assertEqual(seen[-1][0],'clean')
                            wrong+=1
        self.assertEqual((actions,wrong),(264,21))
        rows=[v for s in scopes.values() for v in s]
        self.assertEqual(len(rows),44)
        self.assertEqual(len({r['alias']for r in rows}),35)
        self.assertEqual(len({k for r in rows for k in r['rows']}),30)
        self.assertEqual(sum(t>1 for t in Counter(r['public']for r in rows).values()),8)

    def test_read_current_binding(self):
        from dcatpfi_tools import b3_cli
        from fault_injection.b3.service_reader_bindings import grouped_readers
        checked=0
        for task in TASKS:
            with self.subTest(task=task),patch.dict(os.environ,environment(task)):
                ctl=point(self.view)
                ctl.gate.quarantined=False
                ctl.gate.inflight=0
                rows=bound(task)
                for item in rows:
                    n=item['internal']
                    p='model.layers.0.mlp.experts.routed_experts' if ctl.grouped or ctl.resident else 'model.test'
                    ctl.generation=1
                    ctl.current=dict(owner='probe',key=[ctl.service,'probe',1,n],name=n,site=p)
                    readers=grouped_readers([True])
                    if ctl.ep_routing:
                        p='model.layers.'+item['target_filter']['module_glob']
                        ctl.current['site']=p
                        ctl.layer_paths=tuple(p.replace('*.',str(i)+'.') for i in range(40))
                        readers=grouped_readers([True]*len(ctl.layer_paths))
                    ctl.pinned=dict(site=p,readers=readers,physical_readers=readers)
                    # The current generation was admitted already. Must not
                    # request a Worker candidate or consult a new trial file.
                    with patch.object(ctl,'resolve',side_effect=AssertionError),patch.object(
                            dedicated,'permit',side_effect=AssertionError):
                        listing=asyncio.run(ctl.command('list',{}))
                        shown=asyncio.run(ctl.command('inspect',dict(name=n)))
                    self.assertEqual((listing['exit_code'],shown['exit_code']),(0,0))
                    env=shown['environment']
                    self.assertEqual(listing['environment'],env)
                    self.assertEqual((env['runtime'],env['capability'],env['authorization']),
                                     ('active','bound','checked_at_enable'))
                    self.assertFalse(env['qualification_granted'])
                    for a,b in zip(listing['ranks'],shown['ranks'],strict=True):
                        self.assertEqual(a['value']['recipes'][n],b['value'])
                        self.assertEqual(b['value']['environment'],env)
                        self.assertEqual(b['value']['recipe']['scope'],p)
                    for k,s in listing['sites'].items():
                        if k!=n:
                            self.assertEqual(s['reason'],'SERVICE_ALREADY_ACTIVE' if k in scope()
                                             else 'DEDICATED_TASK_ONLY')
                    listing['public_catalogue']=names.command_catalogue({item['public']})
                    self.assertIn('已开启',str(b3_cli.render(b3_cli.parse(['list']),listing)))
                    self.assertIn('已开启',str(b3_cli.render(b3_cli.parse(['show',item['public']]),shown)))
                    blocked=asyncio.run(ctl.command('enable',dict(name=n,target_filter=item['target_filter'])))
                    self.assertEqual(blocked['code'],'SERVICE_ALREADY_ACTIVE')
                    checked+=1
        self.assertEqual(checked,44)

    def test_current_site_is_generation_bound_and_shows_both_readers(self):
        with patch.dict(os.environ,environment('q4-dp-queries')):
            ctl=point(self.view)
            ctl.gate.quarantined=False
            ctl.gate.inflight=0
            n=bound('q4-dp-queries')[0]['internal']
            site='model.layers.*.self_attn.*'
            main='model.layers.3.self_attn.qkv_proj'
            index='model.layers.3.self_attn.indexer.index_qk_proj'
            ctl.generation=7
            ctl.current=dict(owner='probe',key=[ctl.service,'probe',7,n],name=n,site=site)
            ctl.pinned=dict(site=site)
            ctl.active_discovery={str(r):dict(rank=r,site=site,witness=str(r),
                upstream=dict(unverified=['qsa']),
                dispatch=dict(readers=[dict(qkv=main,index=index)])) for r in ctl.members}
            before=deepcopy(ctl.current)
            response=asyncio.run(ctl.command('inspect',dict(name=n)))
            self.assertEqual(response['exit_code'],0)
            self.assertEqual(response['environment']['warnings'][0]['key'],'qsa')
            for row in response['ranks']:
                self.assertEqual({t['name'] for t in row['value']['targets']},{main,index})
            self.assertEqual(ctl.current,before)
            ctl.generation+=1
            stale=asyncio.run(ctl.command('inspect',dict(name=n)))
            self.assertTrue(stale['status_unknown'])
            self.assertIn('SERVICE_CATALOGUE_STALE',stale['code'])

    def test_source_notices_follow_roles_and_survive_refusal_and_query(self):
        from dcatpfi_tools import b3_cli
        from dcatpfi_tools.service_control import catalogue_environment
        with patch.dict(os.environ,environment('q4-dp-queries')):
            ctl=point(self.view)
            ctl.gate.quarantined=False
            ctl.gate.inflight=0
            n=bound('q4-dp-queries')[0]['internal']
            p='model.layers.*.self_attn.*'
            records={r:dict(rank=r,site=p,witness=str(r),reason='SERVICE_READ_ONLY',
                qsa=dict(ticket='private',upstream=dict(unverified=['q.py','q.py'])),
                expert=dict(permit='hidden',upstream=dict(unverified=['ep.py','q.py'] if i else [])),
                other=dict(upstream=dict(unverified=['unrelated.py']))) for i,r in enumerate(ctl.members)}
            original=deepcopy(records)
            compact=ctl._catalogue_refusal(records,'SERVICE_SITE_UNPROVEN')
            self.assertNotIn('private',str(compact))
            self.assertNotIn('hidden',str(compact))
            self.assertNotIn('site',compact)
            env=catalogue_environment(ctl,n,compact)
            self.assertEqual((env['capability'],env['authorization']),('candidate','missing'))
            expected=env['warnings']
            self.assertEqual([x['key'] for x in expected],['ep.py','q.py'])
            self.assertEqual(expected[0]['locations'],[dict(rank=r,branch='expert') for r in ctl.members[1:]])
            self.assertEqual(len(expected[1]['locations']),2*len(ctl.members)-1)
            ctl.generation=3
            ctl.current=dict(owner='probe',key=[ctl.service,'probe',3,n],name=n,site=p)
            ctl.pinned=dict(site=p)
            ctl._active_plan=NS(roles=('qsa','expert'))
            ctl.active_discovery={str(r):v for r,v in records.items()}
            rows=[dict(rank=r,ok=True,binding=ctl.current['key'],report={},trace=[]) for r in ctl.members]
            with patch.object(ctl,'rpc',return_value=rows) as status,patch.object(dedicated,'permit',side_effect=AssertionError):
                for action in ('inspect','list','status'):
                    reply=asyncio.run(ctl.command(action,dict(name=n)))
                    self.assertEqual(reply['exit_code'],0)
                    self.assertEqual(reply['environment']['warnings'],expected)
                    self.assertEqual(reply['environment']['authorization'],'checked_at_enable')
                status.assert_awaited_once_with('status')
            with patch.object(b3_cli,'_render',return_value=[]):
                text=' '.join(b3_cli.render(b3_cli.parse(['query']),reply))
            self.assertIn('/qsa',text)
            self.assertIn('/expert',text)
            self.assertEqual(text.count('ep.py'),1)
            ctl._active_plan=NS(roles=('expert',))
            scoped=catalogue_environment(ctl,n,ctl.current)
            self.assertTrue(all(x['branch']=='expert' for w in scoped['warnings'] for x in w['locations']))
            self.assertEqual(original,records)

    def test_read_only_reasons(self):
        from dcatpfi_tools import b3_cli
        with patch.dict(os.environ,environment('q4-dp-queries')):
            ctl=point(self.view)
            ctl.gate.quarantined=False
            ctl.gate.inflight=0
            item=bound('q4-dp-queries')[0]
            n=item['internal']
            rows=[dict(rank=r,sites={n:dict(reason='ValueError SERVICE_READ_ONLY',
                        site='model.test',witness=str(r))}) for r in ctl.members]
            last=rows[-1]
            with patch.object(ctl,'rpc',return_value=rows), patch.object(dedicated,'permit',side_effect=AssertionError):
                def inspect():
                    response=asyncio.run(ctl.command('inspect',dict(name=n)))
                    self.assertEqual(response['exit_code'],0)
                    self.assertTrue(all(not r['value']['supported'] for r in response['ranks']))
                    self.assertNotIn('permit',response['sites'][n])
                    return response['environment'],str(b3_cli.render(
                        b3_cli.parse(['show',item['public']]),response))
                env,label=inspect()
                self.assertEqual((env['state'],env['capability'],env['authorization']),
                                 ('unknown','candidate','missing'))
                self.assertIn('未授权',label)
                for reason in ('QSA_BINDING','QSA_SOURCE_UNREVIEWED','SERVICE_TRIAL_SCOPE',None):
                    last['sites']={n:dict(reason=reason)} if reason else {}
                    env,label=inspect()
                    self.assertEqual(env['capability'],'unknown')
                    self.assertIn(f"rank {last['rank']} {reason or 'SERVICE_SITE_MISSING'}",label)
                    if reason=='SERVICE_TRIAL_SCOPE':
                        self.assertEqual(env['authorization'],'denied')

    def test_read_only_candidate_marker_cannot_hide_a_worker_refusal(self):
        for task in ('q4-dp-text','q4-dp-head','q4-dp-cache','q4-dp-queries'):
            with self.subTest(task=task),patch.dict(os.environ,environment(task)):
                ctl=point(self.view)
                n=bound(task)[0]['internal']
                rows=[dict(rank=r,sites={n:dict(candidate_only=True,reason='DP2_READ_ONLY')})
                      for r in ctl.members]
                if task!='q4-dp-queries':
                    rows[-1]['sites'][n]['candidate_only']=False
                with patch.object(ctl,'rpc',return_value=rows),patch.object(
                        dedicated,'permit',side_effect=AssertionError):
                    site=asyncio.run(ctl.resolve([n],catalogue=True))[n]
                self.assertEqual(site['reason'],'SERVICE_SITE_UNPROVEN')
                self.assertNotIn('permit',site)

    def test_restart_marker_cannot_hide_a_worker_refusal(self):
        for task in ('q4-dp-queries',names.RESIDENT_CODES,names.RESIDENT_SCALES):
            with self.subTest(task=task),patch.dict(os.environ,environment(task)):
                ctl=point(self.view)
                n=bound(task)[0]['internal']
                rows=[dict(rank=r,sites={n:dict(reason='EXPLICIT_RESTART_SCOPE_REQUIRED')})
                      for r in ctl.members]
                if ctl.resident:
                    rows[-1]['sites'][n]['reason']='SERVICE_READ_ONLY'
                with patch.object(ctl,'rpc',return_value=rows),patch.object(
                        dedicated,'permit',side_effect=AssertionError),patch(
                        'dcatpfi_tools.service_ep_resident.review_sites',side_effect=AssertionError):
                    site=asyncio.run(ctl.resolve([n],catalogue=True))[n]
                self.assertEqual(site['reason'],'SERVICE_SITE_UNPROVEN')
                self.assertNotIn('permit',site)
                self.assertEqual(site['candidates'][str(ctl.members[-1])]['reason'],
                                 rows[-1]['sites'][n]['reason'])

    def test_reject_mixed_and_unresolved(self):
        with patch.dict(os.environ,environment('q4-dp-persistent')):
            rows=bound('q4-dp-persistent')
            raw=commands.render(rows)
            for corrupted in (raw.replace(b' enable ',b' enable #mechanism# ',1),
                              raw.replace(b'--layers 3',b'--layers 2',1),
                              raw.replace(b' status ',b' disable ',1),
                              raw+raw):
                with self.assertRaises(ValueError):
                    checks.actions(corrupted,rows)
            with patch.dict(os.environ,DCAT_DP_WEIGHT_LAYERS=''):
                with self.assertRaises(ValueError):
                    bound('q4-dp-persistent')
            with patch.dict(os.environ,DCAT_DEDICATED_RECOVERY='RESTART_REQUIRED'):
                with self.assertRaises(ValueError):
                    bound('q4-dp-persistent')
        with patch.dict(os.environ,environment(names.RESIDENT_CODES)):
            with patch.dict(os.environ,DCAT_DEDICATED_RECOVERY=''):
                with self.assertRaises(ValueError):
                    bound(names.RESIDENT_CODES)
