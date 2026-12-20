"""Offline installation proof for literal paired task exports."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from tools.service_release import install_check as ck


def wire(x):
    return (json.dumps(x,sort_keys=True)+'\n').encode()


class UpgradePlan(unittest.TestCase):
    def setUp(self):
        self.home=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ref=self.home/'binding.json'
        self.state=dict(implementation='installed',version='test')
        self.paired=[]
        self.outputs={}
        for key,policy,selectors in (('subset','BOUNDED_SNAPSHOT',[{},dict(layers='3,11')]),
                                    ('stop','RESTART_REQUIRED',[dict(module_glob='*.experts')])):
            rows=[dict(task=key,recovery=policy,target_filter=t) for t in selectors]
            literal=key+'-example'
            d=dict(self.state,task=key,commands=rows,profile='isolated-q4-2x2',literal=literal,
                   cfe_sha256=sha256(literal.encode()).hexdigest(),field_elf_proven=False,
                   control_enabled=False,qualification_granted=False)
            data=wire({k:v for k,v in d.items() if k!='literal'})
            d['commands_sha256']=sha256(data).hexdigest()
            d['export']=dict(exit=0,argv=['dcatpfi-registry','export-cfe','--paired-field','--output',key])
            self.paired.append(d)
            self.outputs[key]=data
        self.doc=dict(schema='paired-source-join.1',profile='isolated-q4-2x2',wheel='current',
                      qualification_granted=False,exports=self.paired,
                      planning=dict(combinations=dict(minimum_profiles=2,items=3),restart_profiles=['stop']))

    def load(self):
        self.ref.write_bytes(wire(self.doc))
        return ck.paired_plan(self.ref,'current')[1]

    def emit(self,args,**settings):
        self.assertEqual(args[:-1],['registry','export-cfe','--paired-field','--output'])
        task=settings['DCAT_DEDICATED_TASK']
        directory=args[-1]
        directory.mkdir(parents=True)
        item=next(x for x in self.paired if x['task']==task)
        (directory/'paired.cfe').write_bytes(item['literal'].encode())
        (directory/'commands.json').write_bytes(self.outputs[task])
        reply=dict(path=str(directory),task=task,recipes=len(item['commands']),
                   cfe_sha256=item['cfe_sha256'],field_elf_proven=False,qualification_granted=False)
        return SimpleNamespace(returncode=0,stdout=wire(reply))

    def test_restore_and_layers_never_borrowed(self):
        p=self.load()
        self.assertEqual(p['stop'][1]['DCAT_DEDICATED_RECOVERY'],'RESTART_REQUIRED')
        self.assertNotIn('DCAT_DP_WEIGHT_LAYERS',p['stop'][1])
        self.assertNotIn('DCAT_DEDICATED_RECOVERY',p['subset'][1])
        self.assertEqual(p['subset'][1]['DCAT_DP_WEIGHT_LAYERS'],'3,11')
        checked=ck.paired_export(self.home/'clean','registry',self.emit,self.state,p)
        self.assertEqual([out['recipes'] for out in checked.values()],[2,1])

    def test_bytes_and_args_checked_separately(self):
        self.outputs['stop']+=b' '
        with self.assertRaisesRegex(ValueError,'PAIRED_EXPORT_BYTES'):
            ck.paired_export(self.home/'bytes','registry',self.emit,self.state,self.load())
        self.paired[1]['commands'][0]['target_filter']['module_glob']='*'
        self.outputs['stop']=self.outputs['stop'][:-1]
        with self.assertRaisesRegex(ValueError,'PAIRED_COMMANDS'):
            ck.paired_export(self.home/'args','registry',self.emit,self.state,self.load())

    def test_missing_scope_and_conflicting_layers(self):
        self.paired[0]['commands'][0]['target_filter']['layers']='2'
        with self.assertRaisesRegex(ValueError,'PAIRED_SELECTION'):
            self.load()
        self.paired.pop(0)
        with self.assertRaisesRegex(ValueError,'PAIRED_ROSTER'):
            self.load()
        self.doc['wheel']='other'
        with self.assertRaisesRegex(ValueError,'PAIRED_REFERENCE'):
            self.load()
