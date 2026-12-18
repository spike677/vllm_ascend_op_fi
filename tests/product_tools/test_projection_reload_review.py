"""Archive checks independent of the online Worker and scheduler handlers."""
import unittest
from copy import deepcopy

from tools.service_validation.reload_review import compare,canonical,verify_flow


def snapshot():
    value=dict(dtype='int8',offset=0,shape=[4],stride=[1],nbytes=4,sha256='01'*32)
    entries={'0.query.'+k:dict(value) for k in ('weight','weight_scale','weight_scale_fp32')}
    return dict(manifest='a',binding='boot',selection='x',entries=entries,declared=1,referenced=1,
                read_bytes=12,modules=1,missing={},rejected={},methods={'0.query':'q'},
                entries_sha256=canonical(entries))


def events():
    control=['pause_generation','collective_rpc','collective_rpc','reset_prefix_cache',
             'reset_encoder_cache','collective_rpc','resume_scheduler']
    return [dict(start=i,elapsed=.5,method=key,value=True if key=='reset_prefix_cache' else None)
            for i,key in enumerate(control)]


class IndependentReview(unittest.TestCase):
    def test_equal_and_changed_derived(self):
        a=snapshot()
        b=deepcopy(a)
        b['binding']='next'
        roles={'0.query'}
        self.assertTrue(compare(a,b,roles)['matched'])
        b['entries']['0.query.weight_scale_fp32']['sha256']='02'*32
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):
            compare(a,b,roles)
        b['entries_sha256']=canonical(b['entries'])
        result=compare(a,b,roles)
        self.assertFalse(result['matched'])
        self.assertEqual(result['changes'],['0.query.weight_scale_fp32'])

    def test_replay_failure(self):
        for issue in ('old','dropped','alias','source','bytes'):
            a=snapshot()
            b=deepcopy(a)
            b['binding']='next'
            if issue=='old': b['binding']=a['binding']
            if issue=='dropped': b['entries'].pop('0.query.weight_scale')
            if issue=='alias': b['entries']['0.query.weight_scale']={'alias':'unknown'}
            if issue=='source': b['manifest']='wrong'
            if issue=='bytes': b['read_bytes']=1
            b['entries_sha256']=canonical(b['entries'])
            with self.assertRaises(ValueError,msg=issue):
                compare(a,b,{'0.query'})

    def test_no_repeated_rpc_and_no_partial_cache(self):
        self.assertEqual(verify_flow(events()),[.5]*3)
        for issue in ('extra','failed','early','order'):
            e=events()
            if issue=='extra': e.insert(2,dict(e[2],elapsed=0))
            if issue=='early': e.pop(2)
            if issue=='failed': e[3]['value']=False
            if issue=='order': e[2]['start']=0.
            with self.assertRaises(ValueError,msg=issue):
                verify_flow(e)
