import copy,unittest
import test_effect_consistency as fixture
from dcatpfi_tools.effect_consistency import review_three, review_processes


def cycles(mechanism='15.alias_detach'):
    values=[fixture.Consistency().record(x) for x in ('a','b','b')]
    for i,r in enumerate(values):
        r['mechanism']=mechanism
        for w in r['workers']:
            p=w['phases'][0]
            for row in p['logits']:row['statistics']['fault_sha256']=str(i+1)*64
            for call in p['hidden_calls']:
                for tensor in call['tensors']:tensor['sha256']=str(i+4)*64
    return values


class AliasReview(unittest.TestCase):
    def test_only_exact_alias_name_has_nondeterministic_fault_exception(self):
        assert review_three(cycles())['status']=='PASSED'
        for name in ('18.api_half','15.alias_detach_extra','external.alias_detach'):
            assert review_three(cycles(name))['status']=='NOT_PASSED'


    def test_alias_hit_and_recovery_still_exact(self):
        for kind in ('hit','hidden','logits','resources'):
            values=cycles();w=values[2]['workers'][0]
            if kind=='hit':w['phases'][0]['hit_observations'][0]['hits'][0]['site']='other'
            elif kind=='resources':w['retained_tensor_bytes']=1
            else:
                p=next(p for p in w['phases'] if p['phase']=='off')
                if kind=='hidden':p['hidden_calls'][0]['tensors'][0]['sha256']='f'*64
                else:p['logits'][0]['statistics']['fault_sha256']='f'*64
            assert review_three(values)['status']=='NOT_PASSED',kind


    def test_alias_zero_effect_cannot_be_waived_by_documented_reason(self):
        values=cycles()
        for w in values[1]['workers']:
            for row in w['phases'][0]['logits']:
                s=row['statistics'];s['fault_sha256']=s['base_sha256'];s['fault_nonfinite']=dict(nan=0,posinf=0,neginf=0)
        assert 'ALIAS_CYCLE_WITHOUT_LOGITS_EFFECT:1' in review_three(values,documented_no_effect={str(i):dict(reason='ignored',evidence_sha256='a'*64) for i in range(8)})['issues']


    def test_alias_cross_process_requires_new_workers_and_effect_and_hits(self):
        a,b,_=cycles();assert review_processes(a,b)['status']=='NOT_PASSED'
        for row in b['worker_identity']:
            row['process_start_identity']=f"proc:fixture:{row['pid']}:999";row['worker_start_identity']='new'+str(row['rank'])
        assert review_processes(a,b)['status']=='PASSED'
        bad=copy.deepcopy(b);bad['workers'][0]['phases'][0]['hit_observations'][0]['hits'].pop()
        assert review_processes(a,bad)['status']=='NOT_PASSED'
        for w in b['workers']:
            for row in w['phases'][0]['logits']:
                s=row['statistics'];s['fault_sha256']=s['base_sha256'];s['fault_nonfinite']=dict(nan=0,posinf=0,neginf=0)
        assert review_processes(a,b)['status']=='NOT_PASSED'

    def test_release_equivalence_uses_same_exact_alias_exception(self):
        from test_final_equivalence import FinalEquivalence
        from dcatpfi_tools.equivalence import review_final
        for name in ('15.alias_detach','18.api_half'):
            a,b,kw=FinalEquivalence().setup_records()
            a['mechanism']=b['mechanism']=name
            b['workers'][0]['phases'][0]['logits'][0]['statistics']['fault_sha256']='f'*64
            assert review_final(a,b,**kw)['status']==('PASSED' if name=='15.alias_detach' else 'NOT_PASSED')
            b['workers'][0]['phases'][0]['hit_observations'][0]['hits'][0]['site']='wrong'
            assert review_final(a,b,**kw)['status']=='NOT_PASSED'
