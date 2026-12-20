"""Installed action grammar and real scope gate. No Worker or service launch."""
import asyncio
from contextlib import redirect_stdout, redirect_stderr
from collections import Counter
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
    return commands.records(set(names.service_public_names()))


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
                                    name=item['internal'],recovery=item['recovery']))) for i in ctl.members])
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
                            reply=call(table['status'])
                            self.assertEqual(reply['active_key'],active)
                            self.assertEqual(reply['public_name'],item['public'])
                            self.assertEqual(call(table['disable'])['code'],'STOP_BEFORE_ADMISSION')
                            self.assertEqual(seen[-1],('clean',dict(expected=active)))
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
