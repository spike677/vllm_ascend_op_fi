import copy
import unittest

from service_load_review20 import cache_proof
from service_accept20 import documented_command,ROOT,receipt,check_route
from q4_preflight19 import read


class Audit(unittest.TestCase):
    def samples(self):
        cold=[dict(prompts=[str(i)],cached=n,started=i+1,ended=i+2,tokens=[[i]],text=[str(i)])
              for i,n in enumerate((0,1152,0))]
        warm=[dict(x,cached=1152,started=x['started']+4,ended=x['ended']+4) for x in cold]
        return cold,warm,dict(restored=cold,name='previous')

    def test_boundaries(self):
        cold,warm,prior=self.samples()
        self.assertTrue(cache_proof([cold]*3,None)['cold_baseline'])
        result=cache_proof([warm,cold,cold],prior)
        self.assertFalse(result['cold_baseline'])
        self.assertEqual(result['warm_idle_indices'],[0,2])
        self.assertFalse(cache_proof([warm,cold,cold],None)['baseline_checked'])
        self.assertFalse(cache_proof([cold,warm,cold],prior)['active_reset'])
        self.assertFalse(cache_proof([cold,cold,warm],prior)['restored_reset'])

    def test_unrelated_prefix(self):
        cold,warm,prior=self.samples()
        for property,value in (('prompts',['other']),('tokens',[[99]]),('started',0),('cached',-1),('cached',0.5)):
            bad=copy.deepcopy(warm)
            bad[0][property]=value
            with self.assertRaises(ValueError):
                cache_proof([bad,cold,cold],prior)

    def test_command(self):
        usage=(ROOT/'native-usage.md').read_text(encoding='utf8')
        for model,rev,capacity in [('v41','vn2',1),('q4','n2',8)]:
            actual=receipt(rev)['native_preflight']['launch']
            self.assertEqual(documented_command(usage,model,capacity),actual)
        multi=documented_command(usage,'v41',8)
        self.assertEqual(multi[multi.index('--max-num-seqs')+1],'8')

    def test_do_not_mix_measurement_or_weak_evidence(self):
        matrix=read(ROOT/'q4-41.json')
        item=receipt('n2')['validated'][0]
        target,=[p for r in matrix['rows'] for p in r['product'] if p['public']==item['public']]
        self.assertTrue(check_route(item,target))
        for changes in (dict(measured_native=True),dict(semantic='0'),dict(real_elf=True)):
            with self.assertRaises(ValueError):
                check_route(dict(item,**changes),target)
        self.assertFalse(check_route(dict(item,recovered=False),target))
        self.assertFalse(check_route(dict(item,ranks=item['ranks'][:1]),target))
