"""A change in one rank, path, stage or wave must not mask its peers."""
import unittest

from tools.service_validation.expert_observations import observe


def _previous(rank, pairs, w13, w2):
    def read(role, changed):
        return dict(role=role, valid=5, eligible=pairs, changed=changed, restored=changed,
                    consumer_reads=1, source_intact=True)

    route = dict(layer=3, physical=0, mapping='replay_cursor', adjacent=pairs,
                 reads=[read('w13', w13), read('w2', w2)])
    return dict(rank=rank, value=dict(report=dict(
        routes=[route], events=dict(readers=2, restored=w13+w2), changed_rows={'p': w13+w2})))


def _rows(first, second):
    return observe('v41-batched-routed', 'b3.input_buffer_swap',
                   dict(identity=[dict(rank=3), dict(rank=1)],
                        ranks=[first, second]))['expert_observations']


class ExpertReads(unittest.TestCase):
    def test_unchanged_skipped_and_changed(self):
        rows = _rows(_previous(3, 2, 2, 0), _previous(1, 0, 0, 0))
        self.assertEqual([r['rank'] for r in rows], [3, 1])
        self.assertEqual([s['observation'] for r in rows for s in r['reads']],
                         ['changed', 'eligible_unchanged', 'no_eligible_rows', 'no_eligible_rows'])
        self.assertEqual([s['restored'] for s in rows[0]['reads']], [2, 0])
        self.assertEqual(rows[0]['reads'][0]['physical'], 0)

    def test_invalid_route(self):
        good = _previous(3, 1, 1, 1)
        for change in [dict(role='w13'), dict(consumer_reads=0), dict(eligible=3),
                       dict(changed=True), dict(restored=0), dict(source_intact=False)]:
            bad = _previous(1, 1, 1, 1)
            bad['value']['report']['routes'][0]['reads'][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                _rows(good, bad)
        with self.assertRaisesRegex(ValueError, 'GROUP'):
            _rows(good, good)

    def test_replayed_and_direct_must_not_be_merged(self):
        records = [[3, 0, 'replay_cursor', 8, 1, {'gate': 8, 'down': 7}, None],
                   [3, 3, 'direct', 1, 0, {'gate': 1, 'down': 0}, None]]
        report = dict(events=dict(target_reads=4, scaled_rows=16),
                      batch_axis=dict(steps=[dict(reads=[rec]) for rec in records]))
        query = dict(identity=[dict(rank=4)], ranks=[dict(rank=4, value=dict(report=report))])
        result = observe('v41-batched-shared', 'scale_transfer_corruption', query)
        rows = result['expert_observations'][0]['reads']
        self.assertEqual([(s['physical'], s['changed']) for s in rows if s['reader']=='down'],
                         [(0, 7), (3, 0)])
        report['events']['scaled_rows'] = 15
        with self.assertRaisesRegex(ValueError, 'SCALED'):
            observe('v41-batched-shared', 'scale_transfer_corruption', query)

    def test_different_boot_owners_do_not_share_activity(self):
        def owner(rank, alive):
            read = dict(valid=alive, eligible=alive, changed=alive, restored=alive,
                        source_intact=True, consumer_reads=1)
            row = dict(adjacent=alive, reads=[dict(read, role=r) for r in ('w13', 'w2')])
            report = dict(records=[row], active_pairs=alive, changed=dict(w13=alive, w2=alive))
            return dict(rank=rank, value=dict(report=report))
        group = dict(identity=[dict(rank=0), dict(rank=1)], ranks=[owner(0, 1), owner(1, 0)])
        out = observe('q4-ep-previous', 'input_buffer_swap', group)['expert_observations']
        self.assertEqual([r['reads'][0]['active_records'] for r in out], [1, 0])
        group['ranks'][1]['value']['report']['changed']['w13'] = 1
        with self.assertRaisesRegex(ValueError, 'OWNER'):
            observe('q4-ep-previous', 'input_buffer_swap', group)

    def test_disjoint_scopes_and_versions_are_not_extra_rows(self):
        from tools.service_validation.projection_coverage import combine
        def sample(run, version):
            contract = dict(row=20, name='previous', version=version)
            pair = dict(contract=contract, reviewed_selected_paths=False, entries=[])
            return dict(run=run, archive_sha=run, model='test', pairs=[pair])
        summary = combine([sample('a', 1), sample('b', 1), sample('c', 2)])
        self.assertFalse(summary['qualification_granted'])
        s = summary['stats']['test']
        self.assertEqual((s['distinct_rows_tested'], s['distinct_variants_tested'],
                          s['scoped_pairs'], s['selected_paths_pairs']), (1, 2, 3, 0))


class SharedSlots(unittest.TestCase):
    def setUp(self):
        from tools.service_validation.expert_observations import shared_waves
        self.cuts = [1, 2]
        self.waves = [dict(hits=[v,v], calls=[v,v], delta=[dict(w13=2*v,w2=0)]*2)
                      for v in (0,1)]
        def step(rank, n):
            requests = ['a','b'] if n == 2 else ['a']
            frame = dict(runner='vllm.v1.worker.gpu.model_runner',profile=False,dummy=bool(rank),
                         total=n,counts=[1]*n,requests=requests)
            # The idle destination still receives real expert work.
            both = int(rank == 1 and n == 2)
            d = dict(engine=0,local=n,members=n,tokens=n,scale_bits=1024 if n==2 else None,
                     changed=2*(n-1),codes=n-1,scales=n-1+both)
            first = dict(role='w13',consumer_reads=1,source_intact=True,domains=[d],
                         **{k:d[k] for k in ('codes','scales','changed')})
            return dict(frame=frame,step=n,extent=n,returned=n,reads=[first,dict(role='w2',changed=0)])
        self.layers = [[[step(rank,n) for n in (1,2)]] for rank in (0,1)]
        self.review = lambda: shared_waves(self.layers, ['a'], self.cuts, self.waves, topk=2)

    def test_intersection_requires_same_slot_and_uses_actual_source(self):
        evidence = self.review()
        first = evidence['first_joint_read']
        self.assertEqual([first[k] for k in ('source_engine','destination_index','wave','step','both')],
                         [0,1,1,2,1])
        self.assertEqual([r['both'] for r in evidence['waves'][1]['by_destination']], [0,1])
        self.assertFalse(evidence['per_request_attribution'])

    def test_different_counts_can_have_zero_intersection(self):
        rec = self.layers[1][0][1]['reads'][0]
        rec['scales'] = rec['domains'][0]['scales'] = 1
        self.assertIsNone(self.review()['first_joint_read'])

    def test_moving_the_boundary_or_claiming_unread_changes_fails(self):
        self.cuts[0] = 2
        with self.assertRaisesRegex(ValueError, 'SHARED_QUERY_DELTA'):
            self.review()
        self.cuts[0] = 1
        self.waves[-1]['delta'][0]['w13'] = 3
        with self.assertRaisesRegex(ValueError, 'SHARED_CHANGE_DELTA'):
            self.review()
        self.layers[1][0][1]['reads'][0]['consumer_reads'] = 0
        with self.assertRaisesRegex(ValueError, 'SHARED_READER'):
            self.review()


class StackObservations(unittest.TestCase):
    def test_count_masked_rows_and_fused_source_separately(self):
        import json
        from fault_injection.b3.service_expert_layers import encode_layers
        ranks = [dict(rank=i) for i in (5,3)]
        paths = ['layer.a','layer.b']
        dispatch = dict(paths=paths,layers=[0,1],mode='shared_int8',unit='producer')
        def rank_report(rank):
            records = []
            table = {}
            for i,path in enumerate(paths):
                w13 = dict(role='w13',valid=4,changed=i,consumer_reads=1,source_intact=True,
                           domains=[dict(members=1,local=3),dict(members=2,local=1)])
                w2 = dict(role='w2',valid=4,changed=0,consumer_reads=1,source_intact=True,
                          reason='FUSED_SOURCE_UNEXPOSED')
                records.append([dict(step=1,frame={},extent=4,frame_hash='a'*64,returned=4,reads=[w13,w2])])
                table[path] = dict(changed=dict(w13=i,w2=0),active_pairs=4)
            return dict(rank=rank,value=dict(report=dict(epoch='key',paths=paths,by_path=table,
                       steps=1,completed_steps=1,**encode_layers('key',rank,paths,records))))
        reply = dict(identity=ranks,ranks=[rank_report(w['rank']) for w in ranks])
        def result(response):
            return observe('q4-ep-stack','b3.batch_scale_crowding',response,
                           dispatch=dispatch)['expert_observations']
        obj = result(reply)
        self.assertEqual(len(obj),2)
        self.assertEqual([x['observation'] for x in obj[0]['reads']],
                         ['eligible_unchanged','fused_source_unexposed','changed','fused_source_unexposed'])
        self.assertEqual([x['eligible'] for x in obj[0]['reads']], [1,0,1,0])
        for field in ('changed','active_pairs','paths'):
            altered = json.loads(json.dumps(reply))
            report = altered['ranks'][1]['value']['report']
            if field=='paths':
                report['paths'].reverse()
            else:
                report['by_path'][paths[1]][field] = {'w13':0, 'w2':0} if field=='changed' else 5
            with self.subTest(field=field), self.assertRaises(ValueError):
                result(altered)

    def test_traffic_counts_logical_tokens_once(self):
        from tools.service_validation.projection_coverage import layer_traffic
        paths = ['first','second']
        dp = [5,3]
        workers = [dict(rank=r,tp=[r],replica=dict(engine=i,dp=dp)) for i,r in enumerate(dp)]
        dispatch = dict(k=2,experts=4,paths=paths,layers=[0,1],layer_axis='ep_stack.1',
                        placement=dict(ep=[3,5],slots=[[2,3],[0,1]]))
        cycle = dict(source_tokens=[2,1],stack_cross_engine=6,remote_to_idle=2,
                     all_experts_observed=True,paths=paths,distribution=[])
        response = dict(ranks=[])
        for i,r in enumerate(dp):
            piece = dict(incoming=[2,1], remote_to_idle=i, unseen=[], changed={'w13':1},
                         orders_sha256='b'*64)
            rep = dict(remote_to_idle=i,experts_seen=[2*i,2*i+1],changed={'w13':1},
                       orders_sha256='b'*64,per_engine={'0':2,'1':1},active_pairs=3)
            cycle['distribution'].append(dict(rank=r,by_path={p:dict(piece) for p in paths}))
            response['ranks'].append(dict(rank=r,value=dict(
                report=dict(paths=paths,by_path={p:dict(rep) for p in paths}))))
        result = layer_traffic(cycle, workers, dispatch, response)
        self.assertEqual(result['source_tokens'],[2,1])
        self.assertEqual((result['active_pairs'],result['from_other_engine'],result['to_idle_engine']),
                         (12,6,2))
        for missing in [dict(stack_cross_engine=3),dict(remote_to_idle=1),dict(source_tokens=[4,2])]:
            with self.assertRaises(ValueError):
                layer_traffic(dict(cycle,**missing), workers, dispatch, response)
        with self.assertRaises(ValueError):
            layer_traffic(cycle,workers,dict(dispatch,placement=dict(ep=dp,slots=[[2,3],[0,1]])),response)
        cycle['distribution'][1]['by_path']['second']['incoming']=[1,2]
        with self.assertRaisesRegex(ValueError, 'LAYER_READER'):
            layer_traffic(cycle,workers,dispatch,response)
