"""Independent checks for row-parallel range evidence and TP propagation."""
from copy import deepcopy
import unittest
import torch

from tools.service_validation import service_trial21 as trial
from fault_injection.b3.service_matmul_reduce import column_proof
from fault_injection.b3.service_matmul_result import boundary_counts
from fault_injection.b3.service_matmul_site import SOURCES

v = trial.range_checks(True)


class RangeV41Audit(unittest.TestCase):
    def test_recipe_limit(self):
        self.assertEqual(trial.load_targets(trial.RANGE_V41_WHEEL,'v41'),(v.NAME,))
        for wheel,wrong in ((trial.RANGE_WHEEL,'v41'),(trial.RANGE_V41_WHEEL,'q4')):
            with self.assertRaises((ValueError,RuntimeError)):
                trial.load_targets(wheel,wrong)

    def test_sites(self):
        common = dict(group=[0,1],sources=SOURCES,operator=v.OP,reduction=v.REDUCTION,post=v.HC,
                      consumer=v.READER,storage_format=2,hidden=5120,local_k=4096,global_k=8192,
                      weight_backing=41943040,groups=8,o_rank=1024,heads=64,pattern='half',exponent=59)
        sites = {str(i):dict(site=v.SITE,role=v.ROLE,method='V41Range',replica=None,
                              witness=str(i)*64,ownership=v.owner(i),dispatch=common,
                              operands={'weight':dict(shape=[5120,4096],stride=[4096,1],dtype=v.common.BF16)})
                 for i in (0,1)}
        v.site_check(sites,True)
        for wrong in ({'reduction':'reduce_scatter'},{'group':[1,0]},{'post':'residual'},
                      {'local_k':1024},{'sources':{}},{'weight_backing':41943041}):
            broken = deepcopy(sites)
            broken['1']['dispatch'].update(wrong)
            with self.assertRaises(ValueError):
                v.site_check(broken,True)

    def test_columns(self):
        x=torch.zeros((2,v.WIDTH),dtype=torch.bfloat16)
        x[0,0],x[0,2],x[1,0]=float('inf'),float('-inf'),float('nan')
        mask=v.expand(column_proof(x),boundary_counts(x))
        self.assertEqual(mask[:3],bytes([1,0,2]))
        self.assertEqual(mask[v.WIDTH],3)
        self.assertEqual(v.sum_classes(mask,mask,mask)['checked'],3)
        perm=mask[::-1]
        with self.assertRaisesRegex(ValueError,'SUM_POSITION'):
            v.sum_classes(mask,mask,perm)
        self.assertEqual(v.sum_classes(bytes([1]),bytes([2]),bytes([3]))['opposite'],1)
        for wrong in ({'sha256':'0'*64},{'uniform':True},{'values':None}):
            with self.assertRaises(ValueError):
                v.expand(dict(column_proof(x),**wrong),boundary_counts(x))

    def report(self,i,n):
        d=dict(member=i,owner=v.owner(i),members=[0,1],group_name='tp:0',local_k=4096,
               accumulator_proven=False,output_replaced=False,joined=n,operand_reads=n,
               in_place=0,received_rows=n*2)
        for stage in ('local','received'):
            for k in v.KINDS:
                d[stage+'_'+k]=2*v.WIDTH*n if k in ('positive_inf','nonfinite') else 0
        return dict(cancellation=d,role=v.ROLE,reader=v.READER,mode=v.MODE,gain=1,steps=n,
                    first_failure=None,rejected=0,missing=0,padding=0,persistent_writes=0,
                    persistent_sha256=[],membership_sha256='d'*64,skipped={},readers=n,
                    attempts=dict(attempts=n,consumed=n,hits=n,failed=0,skips=0),
                    batches={'1-multi':n})

    def test_progress(self):
        a={i:self.report(i,1) for i in (0,1)}
        b={i:self.report(i,3) for i in (0,1)}
        self.assertEqual(v.wave(b,a,micro=True)['by_rank'][0]['valid_rows'],4)
        for change in ({'group_name':'other'},{'operand_reads':2},{'received_rows':3},
                       {'accumulator_proven':True},{'owner':v.owner(0)}):
            bad=deepcopy(b)
            bad[1]['cancellation'].update(change)
            with self.assertRaises(ValueError):
                v.wave(bad,a,micro=True)
        for bad in (a,{0:b[0]}):
            with self.assertRaises(ValueError):
                v.wave(bad,a,micro=True)
