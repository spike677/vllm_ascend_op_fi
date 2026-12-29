from unittest import TestCase

from projection_controls import expected, replay


def tensor(rows,cols):
    return dict(device='npu:0',format=2,dtype='torch.bfloat16',offset=0,
                stride=[cols,1],shape=[rows,cols],backing_bytes=2*rows*cols)


def make_step(rank):
    dispatch='aten.linear.default'
    k,n=2048,124160
    blank=dict(shape=[1,n],dtype='torch.bfloat16',positive_inf=0,negative_inf=0,
               nan=0,zeros=n,finite_nonzero=0,nonfinite=0)
    controls=[]
    for pattern,exp,over in [('half',58,False),('half',59,True),('block512',59,False),
                             ('block256',59,False),('alternating',59,False)]:
        controls.append(dict(k=k,pattern=pattern,exponent=exp,product_exponent=2*exp,
                             operands_verified=True,exact_dot=0,reference_prefix_exceeds_fp32=over,
                             dispatch=dispatch,observed=dict(blank)))
    compare=dict(baseline=blank,free_bytes=5<<30,reserve=(2<<30)+2*n,controls=controls,
                 business_consumed=False,accumulator_proven=False,native_proven=False)
    app=dict(weight_view='direct',dispatch=dispatch,bias=False,native_call_proven=False,
             qualified=False,input=tensor(1,k),weight=tensor(n,k),output=tensor(1,n),comparison=compare)
    return dict(rank=rank,site='language_model.lm_head',tp=[0,1],call=12,rows=1,valid=[0],
                gathers=[True],bias=False,truncated=False,qualified=False,applications=[app],
                edges=[dict(local_inputs=[0],op='vllm.all_gather.default')])


class ControlsReplay(TestCase):
    def setUp(self):
        self.steps={str(rank):[make_step(rank)] for rank in range(2)}
        self.data=dict(build=dict(sha256='abc'),survey=dict(injections=0,qualified=False,
                       actual_native_symbol=False,accumulator_proven=False,jsonl_sha256={},
                       business=[dict(steps=self.steps)]))
        self.step=self.steps['0'][0]
        self.app=self.step['applications'][0]
        self.compare=self.app['comparison']

    def run_check(self):
        return replay(self.data,model='q4',wheel='abc')

    def test_survey_never_grants_a_trial(self):
        import json
        from unittest.mock import patch
        from tools.service_validation import service_trial21 as trial
        for sha in trial.SURVEY_BUILDS:
            build={'sha256':sha,'wheel':'survey.whl'}
            for family in ('q4','v41'):
                profile={'model':family,'operation':'roles-measure'}
                self.assertEqual(trial.reviewed_scope(build,profile),frozenset())
                for other in ('roles','roles-load','admission'):
                    with self.assertRaisesRegex(ValueError,'NOT_THIS_EXPERIMENT'):
                        trial.reviewed_scope(build,dict(profile,operation=other))
            with patch.object(trial.Path,'read_bytes',side_effect=[json.dumps(build).encode(),b'wheel']), \
                    patch.object(trial,'digest',return_value=sha):
                with self.assertRaisesRegex(ValueError,'WHEEL'):
                    trial.validate_trial_build()

    def test_boundaries(self):
        for k,power,size in ((1024,60,4),(2048,59,5),(4096,59,6)):
            orders=list(expected(k))
            self.assertEqual((orders[1],len(orders)),(('half',power,True),size))
        self.assertEqual(list(expected(4096))[2],('block1024',59,True))

    def test_no_elevation(self):
        self.compare['controls'][1]['observed'].update(positive_inf=124160,nonfinite=124160,zeros=0)
        result=self.run_check()
        self.assertFalse(result['control_sent_to_reader'] or result['qualification_granted']
                         or result['accumulator_proven'])
        observed=result['checks']['0']['local_observations']
        self.assertEqual(observed['same_amplitude_zero'],['block512','block256','alternating'])
        self.assertTrue(observed['low_all_zero'])
        self.assertEqual(observed['half_nonfinite'],124160)
        self.assertEqual(result['checks']['1']['local_observations']['half_nonfinite'],0)
        self.assertEqual(result['checks']['0']['controls'][1]['counts']['positive_inf'],124160)

    def test_unequal_generation(self):
        self.step['call']+=1
        with self.assertRaisesRegex(ValueError,'PROBE_PAIR'):
            self.run_check()

    def test_unread(self):
        self.step['edges'][0]['local_inputs']=[]
        with self.assertRaisesRegex(ValueError,'PROBE_ORIGINAL_READER'):
            self.run_check()

    def test_inconsistent_counts(self):
        self.compare['controls'][1]['observed']['nan']=1
        with self.assertRaisesRegex(ValueError,'PROBE_COUNTS'):
            self.run_check()

    def test_pattern_replaced(self):
        self.compare['controls'][2]['pattern']='half'
        with self.assertRaisesRegex(ValueError,'PROBE_REFERENCE'):
            self.run_check()

    def test_truncated_input(self):
        self.app['input']['shape'][-1]=32
        with self.assertRaisesRegex(ValueError,'PROBE_STORAGE'):
            self.run_check()

    def test_duplicate_controls(self):
        self.steps['0'].append(self.step)
        with self.assertRaisesRegex(ValueError,'PROBE_OWNER'):
            self.run_check()
