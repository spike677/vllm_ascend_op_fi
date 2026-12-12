"""CPU simulations only. No imports from the serving stack."""
import unittest
import control_v4 as c

def item(rank):
    audit=dict(rank=rank,control_members=c.MEMBERS,data_members=c.MEMBERS,owner=None,
               recovery_required=False,**dict.fromkeys(c.ZERO,0))
    topology={key:dict(status='known',value=dict(rank=rank,members=c.MEMBERS,local_rank=rank,source='runtime_group'),
                       evidence=dict(process_group_checked=True,api='get_'+key+'_group',source=dict(actual=c.PARALLEL)))
              for key in ('tp','ep')}
    checks=[dict(method=k,binding=dict(admissible=True),source=[dict(admissible=True,actual_sha256=c.RUNNER)])
            for k in ('execute_model','sample_tokens')]
    return dict(rank=rank,ok=True,value=dict(rank=rank,control=c.MEMBERS,boot_id='cpu'+str(rank),
        qualification_granted=False,protocol='stored_batch',source=dict(status='SOURCE_PROVEN',checks=checks),
        audit=audit,topology=topology))

class Tests(unittest.TestCase):
    def setUp(self):
        self.r=[item(i) for i in range(8)]
        self.raw=dict(results=self.r)
        self.v=self.r[-1]['value']
    def refused(self):
        with self.assertRaises(ValueError):c.review(self.raw)
    def test_stable_unordered(self):
        boots=c.review(self.raw)
        self.r.reverse()
        self.assertEqual(boots,c.review(self.raw,boots))
    def test_refusal(self):
        self.r[1]['ok']=False
        self.refused()
    def test_missing(self):
        self.r.pop()
        self.refused()
    def test_duplicate(self):
        self.r[-1]=self.r[0]
        self.refused()
    def test_boot_change(self):
        before=c.review(self.raw)
        self.v['boot_id']='new'
        with self.assertRaises(ValueError):c.review(self.raw,before)
    def test_ep_not_observed(self):
        self.v['topology']['ep']['status']='unknown'
        self.refused()
    def test_tp_used_for_ep(self):
        self.v['topology']['ep']=self.v['topology']['tp']
        self.refused()
    def test_ep_identity(self):
        self.v['topology']['ep']['value']['local_rank']=0
        self.refused()
    def test_mismatch(self):
        self.v['source']['checks'][0]['source'][0]['actual_sha256']='unknown'
        self.refused()
    def test_isolated(self):
        self.v['audit']['recovery_required']=True
        self.refused()
    def test_unreleased(self):
        self.v['audit']['pending']=1
        self.refused()

if __name__=='__main__':unittest.main()
