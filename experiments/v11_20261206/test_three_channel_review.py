import copy
import unittest
from review_three_channel_capture import analyze


class ReviewTests(unittest.TestCase):
    def events(self):
        tensor=dict(storage_id='s',shape=[2,4],stride=[4,1],offset=0,dtype='torch.int8',version=0)
        return [dict(sequence=0,rank=0,frame=1,kind='api_begin',channel='python_api_wrapper',site='prepare',call_id=7),
            dict(sequence=1,rank=0,frame=1,kind='operator',channel='dispatch',name='quant',parent_api_call=7,outputs=[tensor]),
            dict(sequence=2,rank=0,frame=1,kind='operator',channel='dispatch',name='matmul',parent_api_call=7,inputs=[tensor]),
            dict(sequence=3,rank=0,frame=1,kind='api_end',channel='python_api_wrapper',site='prepare',call_id=7)]

    def test_channels_separate_and_relationship_not_promoted_to_consumption(self):
        result=analyze(self.events(),0)
        self.assertEqual(result['operators_inside_api']['prepare'],{'quant':1,'matmul':1})
        self.assertEqual(len(result['dataflow']),1)
        self.assertFalse(result['consumption_proven']);self.assertFalse(result['injection_allowed'])

    def test_wrong_frame_rank_and_partial_view_never_join(self):
        events=self.events();events[2]['frame']=2
        with self.assertRaisesRegex(AssertionError,'PARENT_UNPROVEN'):analyze(events,0)
        events=self.events();events[2]['rank']=1
        with self.assertRaisesRegex(AssertionError,'RANK_MISMATCH'):analyze(events,0)
        events=copy.deepcopy(self.events());events[2]['inputs'][0]=dict(events[2]['inputs'][0],offset=1)
        self.assertEqual(analyze(events,0)['dataflow'],[])

    def test_unfinished_call_rejected(self):
        with self.assertRaisesRegex(AssertionError,'NOT_CLOSED'):analyze(self.events()[:-1],0)


if __name__=='__main__':unittest.main()
