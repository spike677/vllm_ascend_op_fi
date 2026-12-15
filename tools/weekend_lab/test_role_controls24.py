"""Require cold raw controls and separate domains. No verdict from string changes."""
import unittest
from pathlib import Path

from role_controls24 import pairs_report,validate_mix
from role_native24 import relevant
from service_trial21 import text_waves


class Controls(unittest.TestCase):
    def test_pair_scope(self):
        def sample(x,n,group='mix'):
            return dict(started=n,ended=n+0.1,prompt_sha256=group,raw_sha256='0'*64,label='phase',
                        answers=[dict(tokens=[x],text=str(x),first_top5={})])
        reference=[(sample(0,1),sample(1,2))]
        pairs=[(sample(0,3),sample(2,4)),(sample(0,5),sample(2,6))]
        audit=pairs_report(pairs,reference)
        self.assertEqual(audit['repeated_unseen_after_clean'],[(1,0)])
        audit=pairs_report(pairs,reference,[sample(2,7)])
        self.assertFalse(audit['repeated_unseen_after_clean'])
        with self.assertRaisesRegex(ValueError,'PAIR'):
            pairs_report(pairs,reference,[sample(2,8,'short')])

    def test_waves(self):
        waves=text_waves()
        samples={}
        for i in range(6):
            key=f'paired-long-{i:02d}-'
            samples[key+'base']=dict(prompts=waves[-1],cache_salt=key+'base' if i else None,cached=0)
            for j,p in enumerate(waves):
                samples[key+f'work-{j}']=dict(prompts=p,cache_salt=key+'work',cached=0)
            samples[key+'restored']=dict(prompts=waves[-1],cache_salt=key+'restored',cached=0)
        samples['paired-long-warm']=dict(samples[key+'restored'],cached=0)
        status=validate_mix(waves[-1],samples.__getitem__)
        self.assertFalse(status['verified'])
        self.assertIsNone(status['long_hit'])
        self.assertEqual(status['choice'],2)
        for patch,code in [(dict(cached=128),'MIXED_COLD'),(dict(cache_salt='other'),'MIXED_PHASE'),
                           (dict(prompts=waves[0]),'MIXED_PHASE')]:
            with self.subTest(code=code),self.assertRaisesRegex(ValueError,code):
                validate_mix(waves[-1],lambda n:dict(samples[n],**patch) if n==key+'base' else samples[n])
        samples['paired-long-warm']['cached']=4096
        with self.assertRaisesRegex(ValueError,'LAST_CHOICE_COUNTER'):
            validate_mix(waves[-1],samples.__getitem__)

    def test_library_names(self):
        self.assertTrue(relevant(Path('/root/cache/inplace_partial_rotary_mul.so')))
        self.assertTrue(relevant(Path('/torch_npu/_C.cpython-312-aarch64-linux-gnu.so')))
        self.assertFalse(relevant(Path('/other/_C.cpython-312-aarch64-linux-gnu.so')))
        self.assertFalse(relevant(Path('/root/cache/inplace_partial_rotary_mul.so.tmp')))

class JoinProof(unittest.TestCase):
    def test_only_measurement_module_is_extra(self):
        from role_join24 import expected_environment
        env=dict(workers=[dict(software=dict(loaded={'a':'0'})) for _ in range(2)])
        measured=expected_environment(env,{'observer':'1'})
        self.assertEqual(env['workers'][0]['software']['loaded'],{'a':'0'})
        self.assertTrue(all(x['software']['loaded']=={'a':'0','observer':'1'} for x in measured['workers']))
        with self.assertRaisesRegex(ValueError,'OBSERVER_IN_FORMAL'):
            expected_environment(measured,{'observer':'1'})
        measured['workers'][1]['software']['loaded']['a']='changed'
        self.assertNotEqual(measured,expected_environment(env,{'observer':'1'}))

    def test_bfloat16(self):
        import struct
        from role_logits24 import count
        raw=struct.pack('<6H',0x7f80,0xff80,0x7fc1,0xff81,0x7f7f,0)
        self.assertEqual(count(raw,[2,3]),dict(nan=2,pos_inf=1,neg_inf=1))
        with self.assertRaisesRegex(ValueError,'BF16_SHAPE'):
            count(raw,[2,4])

class Publication(unittest.TestCase):
    def test_no_grade_by_name_or_missing_route(self):
        from role_export24 import binding
        def run(**changes):
            return binding(dict(review,**changes),proof)
        review=dict(row='6',version='2',gain='4096',reader='reader',grade='部分机理一致',
                    finding='explicit relation',counterexample='wrong trigger',formal='test')
        recipe=dict(row=6,semantic_version='2',gain=4096,consumer='reader',scope='site',
                    role='rotary',adapter_version='test')
        good=dict(audit=True,recovery='state_verified')
        proof=dict(recipe=recipe,measurement=good,routes={'dcat':good,'cfe':good})
        self.assertFalse(run()['qualification_granted'])
        for delta in (dict(row='22'),dict(version='1'),dict(gain='1'),dict(reader='unknown'),
                      dict(grade=''),dict(counterexample=''),dict(finding='')):
            with self.assertRaises(ValueError):
                run(**delta)
        proof['routes'].pop('cfe')
        with self.assertRaisesRegex(ValueError,'ROUTE_PROOF'):
            run()
