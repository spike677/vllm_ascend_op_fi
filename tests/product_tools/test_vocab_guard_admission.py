import copy,json,unittest
import test_contract as fixture
from dcatpfi_tools.records import load,sha_file,verify_evidence,Refusal

class VocabGuardAdmission(unittest.TestCase):
    setUp=fixture.Registration.setUp
    def prepare(self):
        name='external.row12_lm_head_weight';self.record['mechanism']=name;self.record['class_id']='W.quant'
        p=self.root/'census.json';c=load(p);c['mechanisms'][0]['mechanism']=name;p.write_text(json.dumps(c));self.record['census']['sha256']=sha_file(p)
        for key in ('result','effect','review'):
            p=self.root/(key+'.json');d=load(p);d['mechanism']=name;p.write_text(json.dumps(d));self.record[key]['sha256']=sha_file(p)
        p=self.root/'admission.json';d=load(p);d['mechanism']=name
        for rank in d['ranks']:
            for scope in rank['scopes']:
                r=rank['rank'];scope['vocab_ownership']=dict(start=r*100,end=(r+1)*100,target_token_ids=[10,11,12],census_sha256='c'*64)
                if r==1:
                    scope['coverage']={k:0 for k in scope['coverage']};scope['coverage']['observed']=4
                    scope['guard_reason']='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
        return d
    def run_record(self,d):
        p=self.root/'admission.json';p.write_text(json.dumps(d));self.record['admission']['sha256']=sha_file(p)
        from consistency_fixture import write
        write(self.root,self.record)
        verify_evidence(self.record,self.root)
    def test_vocab_owner_and_observed_nonowner_are_distinct(self):self.run_record(self.prepare())
    def test_unproven_skip_overlap_split_and_false_write_refused(self):
        original=self.prepare()
        for kind in ('reason','positive','overlap','split','changed','census','drift'):
            d=copy.deepcopy(original);s=d['ranks'][1]['scopes'][0]
            if kind=='reason':s.pop('guard_reason')
            elif kind=='positive':d['ranks'][0]['scopes'][0]['coverage']['eligible']=0
            elif kind=='overlap':s['vocab_ownership']['start']=99
            elif kind=='split':s['vocab_ownership']['start']=11
            elif kind=='changed':s['coverage']['changed']=1
            elif kind=='census':s['vocab_ownership']['census_sha256']='d'*64
            else:s['vocab_ownership']['end']=201
            with self.assertRaises(Refusal,msg=kind):self.run_record(d)
