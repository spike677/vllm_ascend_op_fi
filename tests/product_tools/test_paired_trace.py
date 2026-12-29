import copy
import unittest

from tools.service_validation import paired_trace as trace, paired_trace_rows as rows


def response(tokens=(7,8,9,5), selected=(-.5,-.3,-.7,-.8), cached=0, name='external-1'):
    # First two labels are deliberately indistinguishable.
    contents = [dict(logprob=p, token='', top_logprobs=[
        dict(logprob=p-d, token=t) for t,d in (('',0),('',.25),('a',1),('b',2),('c',3))]) for p in selected]
    choice = dict(index=0, token_ids=list(tokens), logprobs=dict(content=contents))
    result = dict(id=name, prompt_token_ids=[12,13,14], choices=[choice],
                  usage=dict(prompt_tokens_details=dict(cached_tokens=cached)))
    return dict(index=4, input_sha256='a'*64, response=result, tokens=list(tokens))


class PairedTrace(unittest.TestCase):
    def setUp(self):
        self.base = response()
        self.off = response((7,8,10,11), (-.5,-.2,-.8,-.3), name='external-2')
        self.delta = trace.first_difference(self.base, self.off)

    def test_prefix_and_ambiguous_display(self):
        d = self.delta
        self.assertEqual((d['step'], d['earlier_selected_score_delta']), (2,1))
        self.assertEqual((d['restored']['position'], d['restored']['token']), (5,10))
        self.assertTrue(d['restored']['two_top_labels_equal'])
        self.assertFalse(d['unselected_token_id_proven'])
        self.assertIsNone(trace.first_difference(self.base, self.base))

    def test_cannot_fill_missing_scores_or_compare_wrong_choice(self):
        for x in (float('nan'), -9999, 0.01, None):
            bad = copy.deepcopy(self.off)
            bad['response']['choices'][0]['logprobs']['content'][2]['top_logprobs'][1]['logprob'] = x
            with self.assertRaisesRegex(ValueError,'TRACE_TOP5'):
                trace.first_difference(self.base,bad)
        bad = copy.deepcopy(self.off)
        bad['response']['choices'][0]['index'] = False
        with self.assertRaisesRegex(ValueError,'TRACE_CHOICE'):
            trace.first_difference(self.base,bad)

    def test_control_exclusions_and_wave_equality(self):
        def check(target, other):
            return trace._control(self.delta,'control',[target,other],0,2,
                                  [self.base,self.base],[self.off,self.base])
        self.assertEqual(check(response(cached=1), self.base)['excluded'], 'CACHE')
        self.assertEqual(check(response((7,4,10,11)), self.base)['excluded'], 'EARLIER_DIVERGENCE')
        self.assertFalse(check(response((7,8,10,11)), self.base)['same_choice_scores_and_ids'])
        self.assertTrue(check(self.off, self.off)['same_choice_scores_and_ids'])
        self.assertFalse(check(self.off, self.off)['same_wave_scores_and_ids'])
        self.assertTrue(check(self.off, self.base)['same_wave_scores_and_ids'])

    def test_candidate_lengths_are_not_an_identity(self):
        tracks = {k:dict(begin=0,end=6) for k in ('r','s')}
        record, = trace.candidates([self.base], tracks)
        self.assertEqual(record['candidates'], ['r','s'])
        self.assertNotIn('rank',record)

    def test_worker_continuity_and_padding(self):
        first = dict(requests=['r'],slots=[1],first=[0],counts=[3],
                     receipt=dict(reader='combine_final'),extent=dict(valid=3,physical=3,padding=0))
        next_step = dict(first, first=[3], counts=[1], extent=dict(valid=1,physical=1,padding=0))
        axis = dict(steps=[first,next_step],omitted=0,engine=1)
        rec = dict(identity=[dict(rank=5,boot='boot',replica=dict(engine=1,tp=[5]))],
                   ranks=[dict(rank=5,value=dict(report=dict(replica_axis=axis)))])
        self.assertEqual(trace.active_spans(rec,{})['r']['end'],4)
        for mutation,reason in ((dict(first=[4]),'TRACE_GAP'), (dict(slots=[2]),'TRACE_GAP'),
                                (dict(extent=dict(valid=1,physical=2,padding=0)),'TRACE_EXTENT')):
            axis['steps'] = [first, dict(next_step, **mutation)]
            with self.assertRaisesRegex(ValueError,reason):
                trace.active_spans(rec,{})


class WorkerSample(unittest.TestCase):
    def setUp(self):
        self.item = response()
        self.grant = dict(run='isolated',boot='boot-8',rank=7,tp=[7,4],generation=3,engine=1,capacity=32)
        self.bridge = dict(owner=self.grant,response_id='external-1',choice=0,internal_sha256='b'*64,
                           slot=31,slot_epoch=3,input_sha256='a'*64,prompt_sha256=trace._sha([12,13,14]),cached=0)
        self.batch = dict(owner=self.grant,local_step=38,request_ids_sha256=['c'*64,'b'*64],
                          idx_mapping=[0,31],query_start_loc=[0,2,3],num_tokens=3,
                          num_tokens_after_padding=4,is_padding=[False,False,False,True],
                          dummy=False,profiling=False,speculative=False,batch_sharder=False,
                          num_sampled=[0,1],num_rejected=[0,0],sampled_ids=[None,9],logits_indices=[1,2],
                          prefix_sha256=trace._sha([12,13,14,7,8]),logits_row=1,positions=[0,1,4,0],
                          input_ids=[11,12,8,0],column_logprobs={'9':-.7,'10':-.95},effective_mask_sha256='e'*64)

    def check(self, bridge=None, **changes):
        return rows.sample(self.item,2,self.grant,self.bridge if bridge is None else bridge,
                           dict(self.batch,**changes),[9,10])

    def test_logits_position_and_output_position_are_distinct(self):
        r = self.check()
        self.assertEqual((r['hidden_row'],r['logits_row'],r['input_position'],r['target_position']), (2,1,4,5))
        self.assertFalse(r['same_schedule_proven'])

    def test_same_slot_reuse_needs_new_epoch_and_bridge(self):
        after = response((7,8,10,11), name='external-2')
        pre = dict(grant=self.grant, bridge=self.bridge, batch=self.batch)
        bridge = dict(self.bridge, response_id='external-2', internal_sha256='d'*64)
        batch = dict(self.batch, local_step=50, request_ids_sha256=['c'*64,'d'*64],
                     sampled_ids=[None,10], column_logprobs={'9':-.95,'10':-.7})
        off = dict(grant=self.grant, bridge=bridge, batch=batch)
        with self.assertRaisesRegex(ValueError,'TRACE_STALE_STEP'):
            rows.paired_samples(self.item,after,pre,off)
        bridge['slot_epoch'] += 1
        proof = rows.paired_samples(self.item,after,pre,off)
        self.assertTrue(proof['same_current_layout'] and proof['same_effective_mask'])
        self.assertTrue(proof['strict_reversal'])
        self.assertFalse(proof['same_schedule_proven'])
        batch['column_logprobs']['9'] = -.7
        batch['effective_mask_sha256'] = 'f'*64
        proof = rows.paired_samples(self.item,after,pre,off)
        self.assertFalse(proof['same_effective_mask'] or proof['strict_reversal'])

    def test_bridge_is_required(self):
        for change in (dict(slot=0), dict(owner=dict(self.grant,boot='stale')),
                       dict(response_id='external-2'),dict(internal_sha256='d'*64),
                       dict(owner=dict(self.grant,tp=[4,7])),dict(choice=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(dict(self.bridge,**change))

    def test_row_masks_and_scores(self):
        for change in (dict(positions=[0,1,5,0]),dict(is_padding=[False]*4),dict(dummy=True),
                       dict(idx_mapping=[31,31]),dict(logits_indices=[1,3]),dict(num_sampled=[0,0]),
                       dict(num_rejected=[0,1]),dict(sampled_ids=[9,8]),dict(logits_row=0),
                       dict(column_logprobs={'9':-.7}),dict(column_logprobs={'9':-.7,'10':-9999}),
                       dict(column_logprobs={'9':-.8,'10':-.95}),dict(effective_mask_sha256=None),
                       dict(request_ids_sha256=['b'*64,'b'*64]),dict(prefix_sha256='e'*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check(**change)


class EncodedScores(unittest.TestCase):
    def setUp(self):
        self.request = dict(temperature=0, logprobs=True, top_logprobs=5, return_token_ids=True)
        self.base = response()
        self.off = response((7,8,10,11), name='off')
        for item, ids in [(self.base, [9,10,3,4,5]), (self.off,[10,9,3,4,5])]:
            item['input_sha256'] = trace._sha(rows.measurement_request(self.request))
            top = item['response']['choices'][0]['logprobs']['content'][2]
            top['token'] = f'token_id:{ids[0]}'
            for entry, token in zip(top['top_logprobs'], ids):
                entry['token'] = f'token_id:{token}'
        self.others = top['top_logprobs']

    def test_identify_api_only(self):
        self.assertNotIn('return_tokens_as_token_ids',self.request)
        evidence = rows.encoded_scores(self.base,self.off,self.request)
        self.assertEqual(evidence['columns'], [9,10])
        self.assertTrue(evidence['strict_reversal'])
        self.assertFalse(evidence['worker_schedule_proven'] or evidence['effective_mask_proven'])
        self.others[1]['logprob'] = self.others[0]['logprob']
        self.assertFalse(rows.encoded_scores(self.base,self.off,self.request)['strict_reversal'])

    def test_missing_id_stays_unknown(self):
        self.others[1]['token'] = 'token_id:20'
        result = rows.encoded_scores(self.base,self.off,self.request)
        self.assertIsNone(result['strict_reversal'])
        self.assertIsNone(result['values'][1][0])

    def test_ambiguous_or_mixed_request(self):
        for label in ('', 'token_id:009', 'token_id:10', 'token_id:-1', '9'):
            self.others[1]['token'] = label
            with self.subTest(label=label), self.assertRaises(ValueError):
                rows.encoded_scores(self.base,self.off,self.request)
        self.off['input_sha256'] = trace._sha(self.request)
        with self.assertRaisesRegex(ValueError,'TRACE_MEASURE_ID'):
            rows.encoded_scores(self.base,self.off,self.request)
        with self.assertRaisesRegex(ValueError,'TRACE_MEASURE_REQUEST'):
            rows.measurement_request(dict(self.request, temperature=.5))
