import unittest
from copy import deepcopy

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_join import packets
from tools.service_validation.ep_packet_review import routes
from tools.service_validation.ep_scale_review import last_read
from test_ep_temporary import sample


class PacketReceipts(unittest.TestCase):
    def test_inverse_and_frame_are_both_required(self):
        pair,layout=sample()
        data=[r['records'][0] for r in pair]
        routes(data,[4,9],layout,2)
        for field,value in (('slots',fingerprint([0])),('owners',fingerprint([(0,0,0)])),
                            ('previous',fingerprint([(1,0)])),('frame_hash','0'*64)):
            copy=deepcopy(data)
            copy[1][field]=value
            with self.assertRaises((ValueError,AssertionError)):
                routes(copy,[4,9],layout,2)

    def test_exact_tail_and_partial_damage(self):
        data,layout=sample()
        args=dict(epoch='a'*64,mode='transfer')
        reports=packets(data,layout,[4,9],k=2,**args)
        self.assertEqual(last_read(reports,reports,[4,9],layout,2,packet=args),0)
        for key,value in (('hits',4),('consumed',0)):
            changed=deepcopy(reports)
            changed[0]['attempts'][key]=value
            with self.assertRaises((ValueError,AssertionError)):
                last_read(reports,changed,[4,9],layout,2,packet=args)

    def test_adjacent_must_have_same_expert_within_same_source(self):
        data,layout=sample()
        pair=[r['records'][0] for r in data]
        for member,r in enumerate(pair):
            r['extent']=2
            r['ids']=[[0,1]]*4
            r['sizes']=[4]
            r['expanded']=[0,0,1,1,-3,-3,2,2]
            r['slots']=fingerprint([2,3])
            r['owners']=fingerprint([(3,member,member),(2,member,member)])
            r['adjacent']=1
            r['previous']=fingerprint([(2,3)])
        f=pair[1]['frame']
        f.update(total=2,counts=[2])
        for record in pair:
            record['frame_hash']=fingerprint([r['frame'] for r in pair])
        routes(pair,[4,9],layout,2)
        f.update(counts=[1,1],slots=[3,9],requests=['1'*64,'2'*64])
        for record in pair:
            record['frame_hash']=fingerprint([r['frame'] for r in pair])
        with self.assertRaises((ValueError,AssertionError)):
            routes(pair,[4,9],layout,2)
        for record in pair:
            record.update(adjacent=0,previous=fingerprint([]))
        routes(pair,[4,9],layout,2)
