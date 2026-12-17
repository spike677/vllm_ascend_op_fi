import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from tools.service_validation.projection_evidence import review


def encoded(x):
    return json.dumps(x,sort_keys=True).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


class ArchiveChecks(TestCase):
    def setUp(self):
        directory=TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder=Path(directory.name)
        inputs=self.folder/'in'
        inputs.mkdir()
        path=inputs/'probe.whl'
        source='fault_injection/b3/service_projection_survey.py'
        with ZipFile(path,'w') as wheel:
            wheel.writestr(source,b'code')
        build=dict(wheel=path.name,sha256=sha(path.read_bytes()))
        prompts=[[n] for n in range(8)]
        for name,doc in [('profile.json',dict(operation='roles-measure',model='q4')),
                         ('build.json',build),('prompts.json',dict(prompt=prompts)),
                         ('projection_survey.py',{})]:
            (inputs/name).write_bytes(encoded(doc))
        manifest={f.name:sha(f.read_bytes()) for f in inputs.iterdir()}
        installed=dict(sha256='installed',version='test')
        self.info=dict(build=build,installed=installed,native_preflight=dict(launch=['vllm','serve','model']))
        software=dict(installed,root='/site-packages',loaded={source:sha(b'code')})
        workers=[dict(tp=[0,1],rank=i,software=software,boot=str(i),survey_only=True,eager=True,measure=True)
                 for i in (0,1)]
        session=dict(service='api',workers=workers,arguments=['model'],
                     build=manifest['build.json'],profile=manifest['profile.json'])
        self.data={'in/inputs.json':encoded(manifest),
                   'device/identity.json':encoded(dict(read_only=True,id=sha(encoded(session)))),
                   'device/completed.json':encoded(dict(injections=0,qualification_granted=False,survey=True))}
        for i in range(2):
            self.data[f'device/projection-{i}.jsonl']=b'\n'.join(
                encoded(dict(boot=str(i),rank=i,call=k,tp=[0,1],qualified=False,truncated=False))
                for k in range(5))
        for i in range(5):
            label='before' if i==0 else f'after-{i-1}'
            item=dict(owner=None,report=dict(idle=True,pins=0),
                      trace=dict(read_only=True,pending=False,failed=None,dropped=0,calls=i+1))
            self.data[f'device/survey-{label}.json']=encoded(dict(
                service='api',identity=workers,inflight=0,active_key=None,exit_code=0,
                ranks=[dict(value=item,rank=k,ok=True) for k in (0,1)]))
        for i,w in enumerate([1,3,8,1]):
            self.data[f'device/survey-{i}.json']=encoded(dict(prompts=prompts[:w],tokens=[[0]*4]*w))
            self.data[f'device/survey-{i}.raw']=b'raw'
        self.hashes={k:sha(b) for k,b in self.data.items()}

    def read(self):
        return review(self.folder,self.data,self.hashes,self.info)

    def test_startup_excluded(self):
        result=self.read()
        self.assertEqual(result['business'][0]['steps']['1'][0]['call'],1)
        self.assertFalse(result['qualified'])
        self.assertFalse(result['accumulator_proven'])

    def test_wrong_owner(self):
        key='device/survey-after-2.json'
        state=json.loads(self.data[key])
        state['ranks'][1]['value']['owner']='other'
        self.data[key]=encoded(state)
        with self.assertRaisesRegex(ValueError,'SURVEY_IDLE'):
            self.read()

    def test_swapped_ranks(self):
        self.data['device/projection-0.jsonl']=self.data['device/projection-1.jsonl']
        with self.assertRaisesRegex(ValueError,'SURVEY_GENERATION'):
            self.read()

    def test_attempt(self):
        self.hashes['device/attempt-0/begin.json']='extra'
        with self.assertRaisesRegex(ValueError,'SURVEY_WRITE'):
            self.read()
