"""Keep observed steps and rows separate from request counts and trace budgets."""
from copy import deepcopy
import unittest
from tools.service_validation import visual_cases as cases


class Continuous(unittest.TestCase):
    def test_profile(self):
        names = sorted(cases.INDIVIDUAL_NAMES | {'b3.row10.batch_scale_crowding'})
        for task in ('q4-ep-stack','q4-dp-queries'):
            self.assertEqual(cases.direct_targets(task,names,cases.SATURATION_SOAK),
                             ['b3.row9.quant_saturation'])
        for task,items in [('q4-ep-routes',names),('q4-ep-stack',names[1:]),('q4-ep-stack',names+names)]:
            with self.assertRaisesRegex(ValueError,'SOAK_TARGET'):
                cases.direct_targets(task,items,cases.SATURATION_SOAK)
        doc=[dict(base64=str(i)) for i in range(7)]
        ordered = cases.saturation_waves(False)
        self.assertEqual([len(x) for x in ordered[:3]],[1,2,8])
        self.assertEqual(ordered[-1],ordered[2])
        item=lambda i: cases.saturation_request(doc,i)
        self.assertEqual(sum(item(seq[0])['max_tokens'] for seq in ordered[4:-1]),528)
        self.assertEqual(item(8)['messages'][0]['content'][1]['text'].count(' blue'),4352)

    def test_evidence(self):
        reports=[dict(events=dict(steps=274),replica_axis=dict(steps=[dict(counts=[1])]*96,
                      omitted=178),valid_rows=dict(k=2310,q=2310)) for i in range(2)]
        axis=cases.saturation_progress(reports,expert=False)
        waves=[dict(progress=deepcopy(axis),hits=[40,20],readers=[80,40])
               for _ in cases.saturation_waves(False)]
        for before in waves[:-1]:
            before['progress'][0].update(steps=270,local_valid=2300)
            before.update(hits=[38,20],readers=[76,40])
        def prove(w):
            return cases.saturation_proof(reports,w,expert=False,registry=False)
        self.assertEqual(prove(waves)['changed_after_probe'],[0])
        for key,change in [('hits',[38,20]),('readers',[76,42]),('hits',[39,0])]:
            broken=deepcopy(waves)
            broken[-1][key]=change
            with self.assertRaises(ValueError):
                prove(broken)
        for key,change in [('steps',100),('retained',95),('local_valid',32)]:
            broken=deepcopy(waves)
            for wave in broken[:-1]:
                for worker in wave['progress']:
                    worker[key]=change
            with self.assertRaises(ValueError):
                prove(broken)

    def test_expert_does_not_multiply_rows_by_depth(self):
        track=dict(completed=320,tokens=4800,local_tokens=0,physical_rows=9600,peak_valid=0,
                   retained=9,schedule='same',max_batched_tokens=8192)
        worker=dict(paths=['x','y'],stream=[track,dict(track)],completed_steps=320,
                    steps=320,records=[None]*9)
        progress,=cases.saturation_progress([worker],expert=True)
        self.assertEqual((progress['local_valid'],progress['global_valid']),(0,4800))
        worker['stream'][1]['schedule']='other'
        with self.assertRaisesRegex(ValueError,'EXPERT_AXIS'):
            cases.saturation_progress([worker],expert=True)
