import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from tools.b2_business.admission_demo import validate_show
from tools.b2_business.server_queue import formal_check

class FormalAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.name='18.api_half'
        self.show=dict(mechanism=self.name,applicability='AVAILABLE',registration=dict(implementation_status='FORMAL_PASS'),
            session=dict(mode='PRODUCT_REGISTERED',candidates=[dict(mechanism=self.name,product_qualified=True)]))
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.case=self.root/'row-0-18_api_half';self.case.mkdir()
        self.write('show.json',self.show)
        self.write('run.json',dict(status='PASSED_FORMAL_ENTRY_ONLY',mechanism=self.name,permit_installed=False))
        self.audit=dict(ranks=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)],
            formal=[dict(rank=r,permit_present=False) for r in (0,1)])
        self.save_audit()
    def write(self,name,data):(self.case/name).write_text(json.dumps(data))
    def sums(self):self.write('SHA256.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.case.iterdir() if p.name!='SHA256.json'})
    def save_audit(self):
        self.write('formal-audit.json',self.audit);self.write('formal-audit.stdout',self.audit);self.sums()
    def check(self):return formal_check(self.root,dict(row=0,mechanism=self.name))
    def test_registered_live_entry(self):
        validate_show(self.show,self.name);self.assertFalse(self.check()['qualification_granted'])
    def test_acceptance_is_not_formal(self):
        self.show['session']['mode']='PRODUCT_ACCEPTANCE_ONLY'
        with self.assertRaisesRegex(ValueError,'CURRENT_RECORD'):validate_show(self.show,self.name)
    def test_static_record_without_live_qualification_rejected(self):
        self.show['session']['candidates'][0]['product_qualified']=False
        with self.assertRaisesRegex(ValueError,'LIVE_CAPABILITY'):validate_show(self.show,self.name)
    def test_unavailable_record_rejected(self):
        self.show['applicability']='NOT_APPLICABLE'
        with self.assertRaisesRegex(ValueError,'CURRENT_RECORD'):validate_show(self.show,self.name)
    def test_permit_any_rank_rejected(self):
        self.audit['formal'][1]['permit_present']=True;self.save_audit()
        with self.assertRaisesRegex(ValueError,'PERMIT_NOT_ABSENT'):self.check()
    def test_missing_rank_rejected(self):
        self.audit['ranks'].pop();self.save_audit()
        with self.assertRaisesRegex(ValueError,'EXACT_RANKS'):self.check()
    def test_nonzero_resource_rejected(self):
        self.audit['ranks'][1]['bindings']=1;self.save_audit()
        with self.assertRaisesRegex(ValueError,'AUDIT_NOT_ZERO'):self.check()
    def test_modified_original_rejected(self):
        self.write('show.json',{})
        with self.assertRaisesRegex(ValueError,'FORMAL_SHA'):self.check()
    def test_ongoing_case_rejected(self):
        self.write('run.json',dict(status='RUNNING',mechanism=self.name));self.sums()
        with self.assertRaisesRegex(ValueError,'NOT_COMPLETE'):self.check()

if __name__=='__main__':unittest.main()
