"""Adversarial read-back checks for the private activation sidecar, independent of injection."""
from collections import Counter
from pathlib import Path
import tempfile
import unittest
import torch

from tools.service_validation.qsa_scale_review import digest,raw_edge
from tools.service_validation.qsa_scale_statistics import comparison


class OperandEvidence(unittest.TestCase):
    def replay(self, change=None):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        counters={('active',i):Counter() for i in (3,7)}
        tails={}
        detail=[]
        for step in (0,1):
            file=Path(tmp.name)/(str(step)+'.pt')
            pos=[0,1,2] if not step else [3]
            f=dict(rows=dict(request_ids=['sample']),positions=pos,step=step,record=[],phase='active')
            values={}
            baseline={}
            owners=[]
            for producer,l in enumerate((3,7),1):
                owners.append(dict(layer=l,main=dict(columns=[1,2,1]),index=dict(columns=2)))
                n=len(pos)
                q=torch.arange((n+1)*3,dtype=torch.int8).reshape(n+1,3)
                s=torch.tensor(([1,2,4] if not step else [8])+[9],dtype=torch.float32)*l
                baseline[step,l]=(q[:n],s[:n],torch.zeros(n,4),torch.zeros(n,2))
                for mode in ('qkv','qsa_index'):
                    main=mode=='qkv'
                    size=n+int(main)
                    z=s[:size].clone()
                    x=q[:size].clone()
                    if main:
                        z[:n]=torch.tensor([1,1,2] if not step else [4])*l
                    if step and l==3:
                        if change=='recursive' and main:
                            z[0]=2*l
                        if change=='wrong_layer' and main:
                            z[0]=4*7
                        if change=='padding' and main:
                            z[-1]=1
                        if change=='mutated_index' and not main:
                            z[0]=4*l
                        if change=='code':
                            x[0,0]+=1
                    tag='edge'+str(len(f['record']))
                    f['record'].append(dict(name=tag,rows=size,role=mode,layer=l,producer=producer))
                    for key,v in dict(dqcode=q,dqscale=s,qmmcode=x,qmmscale=z,result=torch.zeros(
                            size,4 if main else 2)).items():
                        values[tag+key]=v
            torch.save(values,file)
            f['operands_sha256']=digest(file)
            raw_edge(f,file,owners,tails,counters,baseline,detail)
        return counters,detail

    def test_private_pair(self):
        counts,detail=self.replay()
        self.assertEqual(len(detail),8)
        for c in counts.values():
            self.assertEqual((c['rows'],c['changed_scale'],c['cross_changed'],c['no_donor']),(4,3,1,1))

    def test_bad_operands(self):
        for error in ('recursive','wrong_layer','mutated_index','code','padding'):
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.replay(error)

    def test_statistics_are_not_exact_proof(self):
        a=dict(shape=[1],dtype='torch.float',Max=1,Mean=2,Norm=None,Min=0)
        result=comparison(a,dict(a,Max=1+1e-6,Mean=1,Min=float('inf')))
        self.assertEqual((result['changed'],result['nonfinite'],result['unobservable']),(1,1,1))
