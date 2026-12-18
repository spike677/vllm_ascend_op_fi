"""Offline report consistency and effect attribution checks."""
from copy import deepcopy
import unittest

from tools.service_validation.projection_coverage import check_pair, worker_checks, compare, combine, traffic_summary


class Coverage(unittest.TestCase):
    def test_text_missing_only_in_work(self):
        x = dict(index=1, input_sha256='a', text='yes', tokens=[4])
        out, = compare([x], [dict(x, text='', tokens=[0])], [x])
        self.assertTrue(out['on_token_changed'])
        self.assertIsNone(out['on_text_changed'])
        self.assertIs(out['off_token_changed'], False)
        self.assertIs(out['off_text_changed'], False)
        for bad in (dict(x, index=2), dict(x, input_sha256='b'), dict(x, tokens=[])):
            with self.assertRaises(ValueError):
                compare([x], [bad], [x])
        with self.assertRaisesRegex(ValueError, 'CHOICE'):
            compare([x, x], [x], [x])

    def test_any_order_but_same_prompt_and_choice(self):
        a = dict(index=1, input_sha256='a', text='yes', tokens=[4])
        b = dict(index=2, input_sha256='b', text='no', tokens=[9])
        x, y = compare([a,b], [b,a], [dict(b,tokens=[0]),a])
        self.assertFalse(x['off_token_changed'])
        self.assertTrue(y['off_token_changed'])
        self.assertFalse(y['off_text_changed'])

    def test_dual_scope_and_totals(self):
        c = dict(name='example', public='label', version='2')
        wave = dict(calls=[1,1], hits=[1,1], readers=[1,2])
        rows = [dict(variant=c['name'], public=c['public'], version='2',
                     program=p, scope='sel', distribution=[{}, {}], waves=[wave], states_restored=True, both=True,
                     persistent=True, change_on_all_paths=True, qualification_granted=False, **wave)
                for p in ('dcat', 'dcatpfi-registry')]
        self.assertTrue(check_pair(rows, c))
        for changes in (dict(version='1'), dict(scope='different'), dict(program='dcat'),
                        dict(calls=[1,2]), dict(hits=[1]), dict(states_restored=False),
                        dict(qualification_granted=True)):
            with self.assertRaises(ValueError):
                check_pair([rows[0], dict(rows[1], **changes)], c)
        self.assertFalse(check_pair([rows[0], dict(rows[1],change_on_all_paths=False)], c))

    def test_full_members_and_restoration(self):
        group=[dict(rank=i,boot=str(i)) for i in (7,3,12)]
        clean=[dict(w,generation=7,name='test',service='server',ok=True,restored=True,
                    bytes_verified=True,idle_audit=True,synchronized=True,hooks=0,leases=0,
                    bindings=0,owners=0,binding=None,report=dict(idle=True,pins=0)) for w in group]
        worker_checks(clean,group,7,'server','test')
        for changes in (dict(boot='restart'), dict(leases=1), dict(generation=6),
                        dict(bytes_verified=False),dict(restored=False),dict(rank=7)):
            bad=deepcopy(clean)
            bad[1].update(changes)
            with self.assertRaises(ValueError):
                worker_checks(bad,group,7,'server','test')
        for bad in (clean[:-1], clean[::-1]):
            with self.assertRaises(ValueError):
                worker_checks(bad,group,7,'server','test')

    def test_expert_routes_have_two_axes(self):
        workers = [dict(rank=r, tp=[r], replica=dict(dp=[5,3],engine=i))
                   for i,r in enumerate((5,3))]
        cycle = dict(source_tokens=[2,1], cross_engine=3, remote_to_idle=2,
                     all_experts_observed=False, distribution=[
                         dict(rank=5, active_pairs=3, from_engine=[2,1],
                              remote_to_idle=1, experts_seen=[0,1], experts_unseen=[]),
                         dict(rank=3, active_pairs=3, from_engine=[2,1],
                              remote_to_idle=1, experts_seen=[2], experts_unseen=[3])])
        facts = traffic_summary(cycle,workers,2,4)
        self.assertEqual(facts['active_pairs'],6)
        self.assertEqual(facts['experts_seen'],3)
        for overrides in (dict(source_tokens=[1,2]),dict(remote_to_idle=4),
                          dict(cross_engine=1),dict(all_experts_observed=True)):
            with self.assertRaisesRegex(ValueError,'ROUTE'):
                traffic_summary(dict(cycle,**overrides),workers,2,4)
        for changes in (dict(experts_seen=[0]), dict(from_engine=[1,2]),
                        dict(remote_to_idle=3), dict(active_pairs=4)):
            bad = deepcopy(cycle)
            bad['distribution'][1].update(changes)
            with self.assertRaisesRegex(ValueError,'ROUTE'):
                traffic_summary(bad,workers,2,4)
        with self.assertRaisesRegex(ValueError,'ROUTE'):
            traffic_summary(cycle,workers[::-1],2,4)

    def test_large_review_reverse_seek_uses_identical_bytes(self):
        import io
        import tarfile
        from tools.service_validation.qsa_producer_review import _archive
        with io.BytesIO() as raw:
            with tarfile.open(fileobj=raw,mode='w:gz') as tg:
                for key,body in [('a',b'x'*(3<<20)),('b',b'tail')]:
                    item=tarfile.TarInfo(key)
                    item.size=len(body)
                    tg.addfile(item,io.BytesIO(body))
            for limit in (128,4<<20):
                with _archive(raw.getvalue(),limit) as archive:
                    self.assertEqual(archive.extractfile('b').read(),b'tail')
                    self.assertEqual(archive.extractfile('a').read(),b'x'*(3<<20))
            with self.assertRaises(ValueError):
                _archive(raw.getvalue(),-1)

    def test_dual_engine_reads_exclude_dummy_and_preserve_weight_evidence(self):
        from tools.service_validation.projection_coverage import replica_readers
        from tools.service_validation.replica_projection_review import check_axis
        workers=[dict(rank=i,replica=dict(engine=i)) for i in (0,1)]
        sites=dict(readers=[dict(qkv='a',index='b',layer=3)],geometry=dict(layers=[3]))
        cycle=dict(binding_coverage=2,producer_mode='weight',change_domain='persistent_operand',distribution=[])
        response=dict(ranks=[])
        for i in (0,1):
            axis=dict(engine=i,dummy=3,no_forward=1,omitted=0,steps=[
                 dict(counts=[i+1],requests=[str(i)*64],slots=[0])])
            report=dict(replica_axis=axis,events=dict(steps=1),steps=1,open_step=False,
                        recovery_required=False,producer_members={'1':1},multi_reads={},
                        valid_rows={'a':i+1,'b':i+1},physical_reads={'a':1,'b':1},changed_rows={'a':0,'b':0})
            _,sample=check_axis(report,i,{'a','b'},False,{})
            cycle['distribution'].append(dict(replica_axis=sample,path_changes={'a':0,'b':0},
                                              reads_by_modified_path={'a':1,'b':1}))
            response['ranks'].append(dict(rank=i,value=dict(report=report)))
        rows=replica_readers(cycle,workers,sites,response)
        self.assertEqual([r['valid'] for r in rows],[1,2])
        self.assertEqual(sum(p['reads_of_modified_storage'] for r in rows for p in r['physical']),4)
        report['replica_axis']['steps'][0]['requests']=['0'*64]
        with self.assertRaisesRegex(ValueError,'REPLICA_DOMAIN'):
            replica_readers(cycle,workers,sites,response)
        report['replica_axis']['steps'][0]['requests']=['1'*64]
        cycle['distribution'][1]['reads_by_modified_path']['a']=2
        with self.assertRaisesRegex(ValueError,'PERSISTENT_READER'):
            replica_readers(cycle,workers,sites,response)

    def test_window_reuse_does_not_double_count(self):
        x = dict(run='run-0',archive_sha='sealed')
        for y in (x,dict(x,run='other'),dict(x,archive_sha='other')):
            with self.assertRaisesRegex(ValueError, 'DUPLICATE_WINDOW'):
                combine([x,y])

class Traffic(unittest.TestCase):
    def test_both_counts_match_barrier(self):
        from tools.service_validation.projection_coverage import traffic_receipts
        def record(op, n):
            ack = dict(api=0, accepted=n, complete=n, query=dict(operation=op))
            return dict(evidence=dict(operation=op, after={'0': ack}))
        sample = dict(counts_before=[1], counts_after=[9])
        a,b = record('enable', 1),record('disable', 9)
        traffic_receipts(sample, a, b)
        for value in ({'steps': 1}, [True], [8], [9, 0], []):
            with self.assertRaisesRegex(ValueError, 'TRAFFIC_COUNT'):
                traffic_receipts(dict(sample, counts_after=value), a, b)
        a['evidence']['after']['0']['query']['operation']='old'
        with self.assertRaisesRegex(ValueError, 'TRAFFIC_COUNT'):
            traffic_receipts(sample, a, b)
