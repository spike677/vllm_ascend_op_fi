"""The client width alone is never an observation of a scheduled batch."""
import unittest

from tools.service_validation import ep_wave_review as ep


class RouteWaves(unittest.TestCase):
    def setUp(self):
        self.teams=((3,7),(11,19))
        self.reports={r:{'records':[]} for team in self.teams for r in team}
        self.wave=dict(before_steps=0,after_steps=3,changed_steps=[2],valid_tokens=10)
        self.usage=[(1,0),(4,1)]
        for a,b in (([('A',0,2)],[]),([('A',2,4)],[('B',1,7)]),([],[])):
            for i,team in enumerate(self.teams):
                for r in team:
                    source=[[k,0,j,'score'] for k,lo,hi in (a,b)[i] for j in range(lo,hi)]
                    row=dict(source=source+[None],valid_by_engine=[sum(hi-lo for _,lo,hi in group) for group in (a,b)])
                    self.reports[r]['records'].append(row)

    def observe(self,seen=None):
        return ep.schedule(self.reports,self.teams,self.wave,self.usage,seen if seen is not None else set())

    def test_one_on_each_is_not_two_in_one_engine(self):
        x=self.observe()
        self.assertEqual((x['assigned'],x['peak_local'],x['peak_joint'],x['changed_widths']),
                         ([1,1],1,2,[[1,1]]))
        self.assertEqual((x['valid'],x['dummy_steps']),([4,6],1))

    def test_missing(self):
        del self.reports[11]
        with self.assertRaisesRegex(ValueError,'MEMBERS'):
            self.observe()

    def test_tp_duplicate_and_disagreement(self):
        self.reports[7]['records'][0]['source'][0][0]='X'
        with self.assertRaisesRegex(ValueError,'REPLICA'):
            self.observe()
        self.teams=((3,3),(11,19))
        with self.assertRaisesRegex(ValueError,'MEMBERS'):
            self.observe()

    def test_stale_request(self):
        with self.assertRaisesRegex(ValueError,'SOURCE'):
            self.observe({'A'})

    def test_same_id_on_two_engines(self):
        for r in self.teams[1]:
            for x in self.reports[r]['records'][1]['source'][:-1]:
                x[0]='A'
        with self.assertRaisesRegex(ValueError,'POSITION'):
            self.observe()

    def test_hole(self):
        for r in self.teams[0]:
            self.reports[r]['records'][1]['source'][0][2]+=1
        with self.assertRaisesRegex(ValueError,'POSITION'):
            self.observe()

    def test_cached_length_not_ignored(self):
        self.usage[1]=(4,0)
        with self.assertRaisesRegex(ValueError,'INTERVALS'):
            self.observe()

    def test_off_and_on_independent(self):
        b=dict(index=1,input_sha256='1',tokens=[1,2,3,4],text='same')
        r=ep.delta(b,dict(b,tokens=[1,2,1,4]),dict(b,tokens=[2,2,3,4]))
        self.assertEqual((r['on_first'],r['off_first']),(2,0))
        self.assertFalse(r['off_text_changed'])

    def test_swapped_input(self):
        with self.assertRaisesRegex(ValueError,'REQUESTS'):
            ep.answers([dict(index=0,input_sha256='b'),dict(index=1,input_sha256='a')],
                       [0,1],['a','b'],set())

    def test_wrong_protocol(self):
        with self.assertRaisesRegex(ValueError,'PROTOCOL'):
            ep.plan({'protocol':'q4-ep-stack','route_waves':ep.cases.ROUTE_WAVES},[],{})

    def test_submitted_eight_split(self):
        reports={r:{'records':[]} for team in self.teams for r in team}
        for i in range(4):
            for side,team in enumerate(self.teams):
                s=[[str(i*2+side),0,p,'score'] for p in range(4)]
                for r in team:
                    reports[r]['records'].append(dict(source=s,valid_by_engine=[4,4]))
        result=ep.schedule(reports,self.teams,dict(before_steps=0,after_steps=4,changed_steps=[1],
                           valid_tokens=32),[(1,0)]*8,set())
        self.assertEqual((result['offered'],result['assigned'],result['peak_joint']),(8,[4,4],2))

    def omission(self,*,second=None,coord=0):
        groups=((7,),(11,))
        rows={r:{'records':[dict(source=[['id',0,3,'score']] if i==0 else [None],
                            valid_by_engine=[1,0],choices=1,extent=1,local=[4],ids=[[4],[4]],
                            omitted=([[coord,0]] if i else second or []))]} for i,r in enumerate((7,11))}
        return ep.omissions(rows,groups,dict(before_steps=0,after_steps=1,domain_changes=1))

    def test_idle_owner(self):
        result=self.omission()
        self.assertEqual([result[k] for k in ('by_member','by_source','remote','remote_to_idle')],
                         [[0,1],[1,0],1,1])

    def test_dummy_and_double_ownership(self):
        with self.assertRaisesRegex(ValueError,'OWNER'):
            self.omission(coord=1)
        with self.assertRaisesRegex(ValueError,'OWNER'):
            self.omission(second=[[0,0]])
