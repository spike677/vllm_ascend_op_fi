import copy
import os
import unittest
from unittest.mock import patch

from fault_injection.b3.kv_release_contract_monitor import KVReleaseMonitor,envelope
from test_kv_release_contract_protocol import fixture


class KVReleaseMonitorTests(unittest.TestCase):
    def setUp(self):
        p=patch.dict(os.environ,{'DCAT_V11_HOST_ATTESTATION_KEY':'ab'*32});p.start();self.addCleanup(p.stop)
        self.members=(1,3,5,7);self.sources={'engine':'source-sha'}
        self.m=KVReleaseMonitor(3,self.members,'boot-3',lambda s:self.assertEqual(s,self.sources))
        self.m.begin()
        self.payload,self.rows=fixture(self.members);self.seq=0

    def send(self,action,payload,engine='a'*32):
        self.seq+=1
        return self.m.receive(action,envelope(engine,self.seq,action,payload,self.sources,self.members))

    def test_actual_order_requires_local_restore_then_all_rank_ack(self):
        self.send('before_execute',self.payload);self.m.acknowledged('before_execute',self.payload,self.rows[1])
        self.send('before_free',self.payload);ack=self.m.acknowledged('before_free',self.payload,self.rows[1])
        rows=[dict(r,boot_id='boot-'+str(r['rank'])) for r in self.rows];self.assertEqual(rows[1],ack)
        after=dict(request_id=self.payload['request_id'],request_generation=self.payload['request_generation'],
            free_payload=self.payload,acks=rows,allocator_returned=True)
        self.send('after_free',after)
        self.assertEqual(self.m.report()['outstanding'],0)
        self.assertEqual(self.m.report()['events'][-1]['kind'],'release_complete')

    def test_free_before_restore_and_tampered_local_ack_refused(self):
        self.send('before_execute',self.payload)
        with self.assertRaisesRegex(ValueError,'ALLOCATOR_BEFORE_RESTORE'):
            self.send('after_free',self.payload)
        self.send('before_free',self.payload);self.m.acknowledged('before_free',self.payload,self.rows[1])
        rows=[dict(r,boot_id='boot-'+str(r['rank'])) for r in self.rows];rows[1]['boot_id']='restarted'
        after=dict(request_id=self.payload['request_id'],request_generation=self.payload['request_generation'],
            free_payload=self.payload,acks=rows,allocator_returned=True)
        with self.assertRaisesRegex(ValueError,'LOCAL_ACK_CHANGED'):self.send('after_free',after)

    def test_replay_bad_mac_wrong_engine_and_changed_pages_refused(self):
        packet=envelope('a'*32,1,'before_execute',self.payload,self.sources,self.members)
        self.m.receive('before_execute',packet)
        with self.assertRaisesRegex(ValueError,'SEQUENCE'):self.m.receive('before_execute',packet)
        bad=copy.deepcopy(packet);bad['statement']['ordinal']=2
        with self.assertRaisesRegex(ValueError,'MAC'):self.m.receive('before_execute',bad)
        self.seq=1
        with self.assertRaisesRegex(ValueError,'INSTANCE_CHANGED'):self.send('before_execute',self.payload,engine='b'*32)
        with self.assertRaisesRegex(ValueError,'PAGE_CHANGED'):self.send('before_free',dict(self.payload,pages=[[2,18]]))

    def test_capture_budget_fails_closed_without_unbounded_events(self):
        self.m.limit=1
        self.send('before_execute',self.payload);self.m.acknowledged('before_execute',self.payload,self.rows[1])
        self.send('before_free',self.payload);self.m.acknowledged('before_free',self.payload,self.rows[1])
        report=self.m.report()
        self.assertEqual(len(report['events']),1);self.assertEqual(report['dropped'],1)
        self.assertFalse(report['complete'])


if __name__=='__main__':unittest.main()
