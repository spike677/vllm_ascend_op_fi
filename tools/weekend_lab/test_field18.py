"""Offline regressions against the exact delivery modules, including the real trial loop."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from routes18 import candidates,select,group,policy,stages,reconcile,qkv_geometry,LEVELS,state_action
from pack18 import O,FIELD,STAGE,pack,sha
from mechanism18 import mapping,apply_review
from sitefacts18 import records

def read(p):return json.loads(p.read_bytes())

def load(p):
    spec=importlib.util.spec_from_file_location('_trial_'+p.stem,p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.spec=dict(row=18,files={'norm.py':'a'},expected={'site':'l.1.norm'},alternative='check inputs')
        self.seen=dict(site='l.1.norm',files={'norm.py':'a'})
    def level(self,**changes):
        return policy(self.spec,{**self.seen,**changes})['route']
    def test_rename_and_extra_plugin(self):
        self.assertEqual(self.level(image='renamed',image_id='d312',files={'norm.py':'a','unused.py':'b'}),LEVELS[0])
    def test_source_drift_is_exploration(self):
        self.assertEqual(self.level(files={'norm.py':'b'}),LEVELS[2])
        self.assertEqual(stages(LEVELS[2]),('observe','trial','inject'))
    def test_proxy(self):
        self.assertEqual(self.level(overrides=['wrapper:forward']),LEVELS[2])
    def test_missing(self):
        self.assertEqual(stages(self.level(missing=['not_found'])),())
    def test_path_selection(self):
        class Model:
            def named_modules(self,**kwargs):
                return [('outer.layers.5.attn.q_norm',object()),('outer.layers.1.other.q_norm',object())]
        src='layers.3.attn.q_norm'
        options=candidates(Model(),src,18)
        self.assertEqual(select(src,options),('outer.layers.5.attn.q_norm',None))
        self.assertEqual(self.level(site=options[0]),LEVELS[1])
        self.assertEqual(select(src,options+['alt'],{}),(None,'REQUEST_NOT_TRIGGERED'))
        self.assertEqual(select(src,options+['alt'],{options[0]:1,'alt':1})[1],'AMBIGUOUS_TARGET')
        self.assertEqual(select(src,options+['alt'],{'alt':1}),('alt',None))
    def test_sharded_qkv(self):
        for tp,width in [(2,4608),(4,2560),(8,1536)]:
            self.assertEqual(sum(qkv_geometry(2048,32,2,256,tp,(2048,width),(width,),29)),width)
        for size,scale,fmt in [(4608,2560,29),(2560,2560,2),(2560,4608,29)]:
            with self.assertRaises(ValueError):qkv_geometry(2048,32,2,256,4,(2048,size),(scale,),fmt)
    def test_actual_members(self):
        for n in (4,8):
            ranks=[30-3*i for i in range(n)]
            rows=[dict(rank=v,tp=ranks,ep=ranks,dp=[v],tp_rank=i) for i,v in enumerate(ranks)]
            self.assertEqual(group(rows[::-1]),ranks)
            with self.assertRaises(ValueError):group(rows[:-1])
            rows[0]['tp_rank']=3
            with self.assertRaises(ValueError):group(rows)
    def test_different_risk_gates(self):
        self.assertEqual(self.level(snapshot=False,cache_private=False,collective_safe=False),LEVELS[0])
        for i in (2,12,14,21,38,40):
            self.spec['row']=i
            self.assertEqual(self.level(snapshot=False,cache_private=False,collective_safe=False),LEVELS[3])
    def test_all_ranks(self):
        answers=[dict(rank=5,version='a',site='k',route=LEVELS[0]),dict(rank=8,version='a',site='k',route=LEVELS[2])]
        self.assertEqual(reconcile(answers,[8,5]),LEVELS[2])
        answers[1]['route']=LEVELS[3]
        self.assertEqual(reconcile(answers,[8,5]),LEVELS[3])
        with self.assertRaises(ValueError):reconcile(answers[:1],[8,5])
    def test_no_full_weight_scan(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for name in ('config.json','quant_model_description.json','model.safetensors.index.json'):
                (p/name).write_text('{}')
            old=records(p)
            (p/'anything.safetensors').write_bytes(b'new')
            self.assertEqual(len(old),3)
            self.assertEqual(records(p),old)
    def test_isolation(self):
        facts=dict(drained=True,removed=True,restored=True,idle=True,healthy=True,communication_ok=True)
        self.assertEqual(state_action(**facts),'CONTINUE')
        for k in facts:self.assertEqual(state_action(**{**facts,k:None}),'ISOLATE')
    def test_metrics_independent(self):
        for model in ('q4','v41'):
            doc=read(O/('active41-'+model+'.json'))
            rows=doc['rows']
            self.assertEqual(len(rows),41)
            for row in rows:
                row.update(conclusion='待复核',answer_changed=False)
            metrics=apply_review(model,rows,[])
            self.assertEqual(metrics['original'],doc['metrics']['original'])
            self.assertEqual(metrics['answer_changed'],[])
            self.assertEqual(metrics['historical_reproduced'],[])
            rows[1]['injection_proven']=False
            with self.assertRaises((AssertionError,RuntimeError,ValueError)):apply_review(model,rows,[])

class ActualDriverTests(unittest.TestCase):
    def execute(self,level,fail=None):
        path=FIELD/('q4-field18-'+os.environ.get('Q4_VERSION','f202cd51719e')+'.zip')
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as d,zipfile.ZipFile(path) as z:
            self.addCleanup(lambda:None)
            try:
                os.chdir(d)
                root=Path(d)
                for n in ('series.py','qkv17.py','qkv-site.json','request-18.json','q4_field17.py'):
                    (root/n).write_bytes(z.read('profiles/text18/'+n))
                (root/'installed-identity.json').write_text(json.dumps(read(root/'qkv-site.json')['identity']))
                mod=load(root/'series.py')
                observed=[]
                paused=False
                site='layers.5.attn.q_norm'
                def call(path,data=None,timeout=0):
                    nonlocal paused
                    if path=='/is_paused':return dict(is_paused=paused)
                    if path.startswith('/pause'):
                        self.assertFalse(paused)
                        paused=True
                        return dict(status='paused')
                    if path=='/resume':
                        self.assertTrue(paused)
                        paused=False
                        return dict(status='resumed')
                    if path=='/health':return {}
                    if path=='/v1/completions':
                        self.assertFalse(paused)
                        return dict(choices=[dict(token_ids=[1]*4,logprobs=dict(tokens=[1]*4),text='abcd')])
                    self.assertTrue(paused)
                    op,mode,owner,pin=data['args']
                    step=owner.split('-')[-1]
                    if op in ('observe','inject'):observed.append((op,step))
                    live=step!='observe'
                    ok=not (fail=='miss' and step=='trial')
                    return dict(results=[dict(rank=i,pid=i+2,site=site,owner=owner,idle=True,
                        restored=not(fail=='restore' and step=='trial'),calls=1,reads=int(ok),
                        writes=int(live),changed=int(live),proof=[]) for i in mod.members])
                mod.call=call
                mod.name='field'
                mod.level=level
                mod.members=[9,14]
                mod.world=2
                mod.selected=18
                saved={}
                mod.save=saved.__setitem__
                if fail=='restore':
                    with self.assertRaises(AssertionError):mod.run()
                    self.assertTrue(paused)
                else:
                    mod.run()
                    self.assertFalse(paused)
                return observed,saved
            finally:os.chdir(old)
    def test_real_driver_executes_extra_trial(self):
        for level in LEVELS[:3]:
            got,files=self.execute(level)
            self.assertEqual([k for _,k in got],list(stages(level)))
            self.assertTrue(files['18-inject-comparison']['hit'])
    def test_trial_miss_is_not_a_pass(self):
        got,f=self.execute(LEVELS[2],'miss')
        self.assertNotIn('18-inject-close',f)
        self.assertFalse(f['18-trial-comparison']['hit'])
    def test_restore_failure_remains_isolated(self):
        got,f=self.execute(LEVELS[2],'restore')
        self.assertNotIn('18-inject-close',f)

if __name__=='__main__':unittest.main()
