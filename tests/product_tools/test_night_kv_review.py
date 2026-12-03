import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from review_kv_range import review,COUNTS


def fixture():
    snapshots={};census=[]
    for rank in (0,1):
        events=[];regions=[];readers=[]
        for i,size in enumerate((19,1,1,1),1):
            name='site|'+str(i)
            event={k:1 for k in COUNTS};event.update(failed=0,changed=int(rank==0 or i>1),
                request_id='request',site='site',sequence=i,slot_mapping=list(range(size)),regions=[name])
            events.append(event)
            regions.append(dict(name=name,consumed=1,restored=1,before_sha256='a'*64,
                                restored_sha256='a'*64,readers=(3,3,2,1)[i-1]))
            readers.append(dict(region=name,request_id='request',device_read_completed=True))
        v=dict(enabled=True,owner='rank-'+str(rank),generation=2,selected_sites=['site'],
               events=events,region_events=regions,readers=readers,reader_observations=9,
               coverage={k:sum(e[k] for e in events) for k in COUNTS})
        snapshots[rank]=[v];census.append(dict(rank=rank,full_attention_modules=['site']))
    return snapshots,census


class KVRangeReview(unittest.TestCase):
    def check(self,s,c):return review(s,c,prompt_tokens=19,completion_tokens=4,requests=1)
    def test_rank_local_owners_and_distinct_counter_bases(self):
        s,c=fixture();d=self.check(s,c)
        self.assertEqual(d['issues'],[])
        self.assertEqual(d['ranks']['0']['calls'],4)
        self.assertEqual(d['ranks']['0']['reader_observations'],9)
        self.assertFalse(d['qualification_granted'])
    def test_same_counts_different_rank_request_is_rejected(self):
        s,c=fixture()
        for e in s[1][0]['events']:e['request_id']='other'
        for r in s[1][0]['readers']:r['request_id']='other'
        self.assertIn('CROSS_RANK_REQUEST_CALL_JOIN_MISMATCH',self.check(s,c)['issues'])
    def test_restore_and_reader_proofs_cannot_be_missing(self):
        s,c=fixture();s[0][0]['region_events'][0]['restored_sha256']='b'*64
        s[1][0]['readers'].pop()
        d=self.check(s,c)
        self.assertIn('REGION_BYTE_RESTORE_UNPROVEN:0',d['issues'])
        self.assertIn('REGION_REAL_READER_UNPROVEN:1',d['issues'])
    def test_unknown_counters_are_not_zero_filled(self):
        s,c=fixture();s[0][0]['events'][0]['observed']=None
        d=self.check(s,c)
        self.assertIsNone(d['ranks']['0']['coverage'])
        self.assertIn('CALL_COUNTER_INVALID:0',d['issues'])
    def test_identity_drift_and_wrong_steps_rejected(self):
        s,c=fixture();early=copy.deepcopy(s[0][0]);early['owner']='foreign';s[0].insert(0,early)
        s[1][0]['events'][0]['slot_mapping']=[1]
        d=self.check(s,c)
        self.assertIn('PER_RANK_PROVIDER_IDENTITY_CHANGED:0',d['issues'])
        self.assertIn('WRITER_STEP_OR_TOKEN_COUNT_MISMATCH:1',d['issues'])


if __name__=='__main__':unittest.main()
