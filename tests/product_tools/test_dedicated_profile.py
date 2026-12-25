"""Run the actual sealed task selection before an image or device is required."""
import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.service_validation.visual_cases import require
from dcatpfi_tools import service_dedicated_worker as worker


HERE=Path(__file__).resolve().parents[2]/'tools'/'service_validation'
PROTOCOLS=('q4-dp-text','q4-dp-cache','q4-dp-roles','q4-dp-attention')


def select(profile,env):
    code=(HERE/'dedicated_trial.py').read_text(encoding='utf-8')
    body=ast.parse(code).body
    start=next(i for i,v in enumerate(body) if isinstance(v,ast.Assign)
               and getattr(v.targets[0],'id',None)=='TEXT_TASKS')
    stop=next(i for i,v in enumerate(body) if isinstance(v,ast.Assign)
              and getattr(v.targets[0],'id',None)=='API_COUNT')
    from tools.service_validation import visual_cases as cases
    scope=dict(PROFILE=profile,os=os,require=require,V41=False,cases=cases,
               CACHE_DELTA=profile.get('exercise')==cases.CACHE_DELTA,
               TAIL_DELTA=profile.get('exercise')==cases.TAIL_DELTA)
    with patch.dict(os.environ,DCAT_DEDICATED_TASK=env):
        exec(compile(ast.Module(body[start:stop],[]),'dedicated_trial.py','exec'),scope)
        if scope['DP_TEXT']:
            assert worker.dp_text() and worker.local_adapter() is scope['local_text']
        return scope


class ProfileTest(unittest.TestCase):
    def test_sealed_pairs(self):
        for p in PROTOCOLS:
            profile=dict(model='q4',operation='dedicated-visual',protocol=p,api_count=1)
            with self.subTest(protocol=p):
                z=select(profile,p)
                self.assertTrue(z['DP_TEXT'])
                self.assertEqual(z['DP_CACHE'],p=='q4-dp-cache')
                self.assertEqual(z['DP_ROLES'],p=='q4-dp-roles')
                self.assertEqual(z['DP_ATTENTION'],p=='q4-dp-attention')
                self.assertEqual(set(z['PRODUCTION_NAMES']),set(z['local_text'].NAMES))
                self.assertIn('"$protocol" == '+p,(HERE/'dedicated_entry.sh').read_text(encoding='utf-8'))
            for wrong in ('',*PROTOCOLS,'tp-sum'):
                if p!=wrong:
                    with self.assertRaisesRegex(ValueError,'TEXT_TASK'):
                        select(profile,wrong)
            with self.assertRaisesRegex(ValueError,'TEXT_TASK'):
                select(dict(profile,protocol='foreign'),p)
            with self.assertRaisesRegex(ValueError,'TEXT_PROFILE'):
                select(dict(profile,api_count=2),p)
            with self.assertRaisesRegex(ValueError,'TEXT_NO_GRANT'):
                select(dict(profile,text_control=True),p)
            if p in ('q4-dp-text','q4-dp-attention'):
                control=select(dict(profile,text_control='no-grant.1'),p)
                self.assertTrue(control['TEXT_CONTROL'])
                self.assertEqual(control['PRODUCTION_NAMES'],z['PRODUCTION_NAMES'])
                with self.assertRaisesRegex(ValueError,'TEXT_PROFILE'):
                    select(dict(profile,text_control='no-grant.1',exercise='override'),p)
            else:
                with self.assertRaisesRegex(ValueError,'TEXT_NO_GRANT'):
                    select(dict(profile,text_control='no-grant.1'),p)

    def test_attention_control_has_no_grant_or_write_calls(self):
        from hashlib import sha256
        import json
        import tempfile
        import time
        from types import SimpleNamespace
        from tools.service_validation import visual_cases as cases
        profile=dict(model='q4',operation='dedicated-visual',protocol='q4-dp-attention',
                     api_count=1,text_control='no-grant.1')
        pair=select(profile,profile['protocol'])
        names=pair['PRODUCTION_NAMES']
        self.assertEqual(len(names),2)
        nodes=ast.parse((HERE/'dedicated_trial.py').read_text(encoding='utf-8')).body
        reader,=[n for n in nodes if isinstance(n,ast.FunctionDef) and n.name=='text_control']
        calls=[]
        def infer(label,items):
            calls.append((label,tuple(items)))
            return [dict(input_sha256=sha256(json.dumps(cases.text_request(i),sort_keys=True).encode()).hexdigest())
                    for i in items]
        view=dict(sites=[dict(sites={name:dict(candidate_only=True,reason='DP2_READ_ONLY')
                                     for name in names})for _ in range(2)])
        census=dict(run='unarmed',tp={0:[0],1:[1]},ep=[0,1])
        proc=SimpleNamespace(poll=lambda:None)
        with tempfile.TemporaryDirectory() as folder, patch(
                'dcatpfi_tools.service_replicas.merge_views',return_value=census):
            pair.update(ROOT=Path(folder),RUN='unarmed',startup_views=lambda:[view],cases=cases,
                        time=time,save=lambda *_:None,EXERCISES=names,infer=infer,idle=lambda _:None)
            exec(compile(ast.Module([reader],[]),'dedicated_trial.py','exec'),pair)
            results=list(pair['text_control'](proc,time.monotonic()))
            self.assertEqual([r['name'] for r in results],[n for n in names for _ in range(2)])
            self.assertTrue(all(not r['authorized'] and r['injections']==0 and r['passes']==3 for r in results))
            self.assertEqual([x[1] for x in calls],[(6,)]+[(0,),(1,2),(3,4,5)]*12)
            calls.clear()
            marker=Path(folder)/'permit.json'
            marker.touch()
            with self.assertRaisesRegex(ValueError,'CONTROL_NOT_IDLE'):
                list(pair['text_control'](proc,time.monotonic()))
            marker.unlink()
            view['sites'][1]['sites'][names[-1]]['permit']=True
            with self.assertRaisesRegex(ValueError,'TEXT_CONTROL_SITES'):
                list(pair['text_control'](proc,time.monotonic()))
            self.assertFalse(calls)

    def test_attention_unextended_uses_the_same_dp_text_inputs(self):
        from hashlib import sha256
        import sys
        from tools.service_validation import build_dedicated
        with patch.object(sys,'path',[str(HERE),*sys.path]):
            import qsa_plain as plain
            import replica_cold
            native=plain.unextended(plain.ATTENTION)
            self.assertEqual(native,replica_cold.COMMAND[:-4]+['--api-server-count','1'])
            self.assertFalse(set(native)&{'--middleware','--worker-extension-cls'})
            self.assertIn('--enable-expert-parallel',native)
            self.assertEqual(plain.unextended('qsa-plain'),plain.COMMAND[:-4]+['--api-server-count','1'])
            self.assertEqual(plain.unextended('qsa-plain')[plain.COMMAND.index('--tensor-parallel-size')+1],'2')
            with patch.object(replica_cold,'COMMAND',['--middleware','unexpected',*replica_cold.COMMAND]):
                with self.assertRaisesRegex(ValueError,'PLAIN_EXTENSION'):
                    plain.unextended(plain.ATTENTION)
            hashes=plain.cases.text_hashes(None)
            for cycle in range(4):
                waves=list(plain.sequence(plain.ATTENTION,cycle,True))
                self.assertEqual([k for k,_ in waves],[f'plain-{cycle}-{p}-{i}'for p in range(3)for i in range(3)])
                self.assertEqual([[sha256(plain.payload(tag,x,True,4,text=True)).hexdigest()
                                   for x in ids] for tag,ids in waves],hashes*3)
            for wrong in (dict(dp_text=True),dict(dp_attention=True,text_control=True),
                          dict(dp_attention=True,api_count=2),dict(dp_attention=True,model='v41')):
                with self.assertRaisesRegex(ValueError,'ATTENTION_PLAIN_SCOPE'):
                    build_dedicated.stage(None,None,**dict(dict(api_count=1,attention_plain=True),**wrong))
