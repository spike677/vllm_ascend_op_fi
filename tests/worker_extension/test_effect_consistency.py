import copy,unittest
from types import SimpleNamespace as N
from tools.effect_raw_hits import ProductHitReader
from tools.effect_consistency import review_three,review_processes


class Consistency(unittest.TestCase):
    def test_query_partition_prefill_is_not_fabricated_as_decode_injection(self):
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='28.fia.query_partition_proxy'
            for w in r['workers']:
                o=w['phases'][0]['hit_observations'][0];original=o['hits']
                o.update(execution_scope='FRESH_PREFILL_QUERY_PARTITION',
                    hits=[h for h in original if h['requests'][0]['generation_position']==0],
                    ineligible_calls=[dict(h,applied=False,failed=False,reason='DECODE_OR_CACHED_PREFIX_OUTSIDE_PREFILL_VARIANT')
                        for h in original if h['requests'][0]['generation_position']>0])
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for kind in ('prefill','missing_decode','fake_decode','reason'):
            c=copy.deepcopy(b);o=c['workers'][0]['phases'][0]['hit_observations'][0]
            if kind=='prefill':o['hits'].pop()
            elif kind=='missing_decode':o['ineligible_calls'].pop()
            elif kind=='fake_decode':o['hits'].append(dict(o['ineligible_calls'][0],applied=True))
            else:o['ineligible_calls'][0]['reason']='inferred'
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_vocab_nonowner_requires_actual_nonoverlapping_shard_and_all_reads(self):
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='external.row12_lm_head_weight'
            for w in r['workers']:
                rank=w['rank'];o=w['phases'][0]['hit_observations'][0]
                o.update(execution_scope='VOCABULARY_SHARDED_WEIGHT',vocab_ownership=dict(start=rank*100,end=(rank+1)*100,target_token_ids=[10,11,12],guard=rank==1))
                if rank:
                    o['ineligible_calls']=[dict(h,applied=False,failed=False,reason='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK') for h in o['hits']];o['hits']=[]
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for bad in ('missing_read','overlap','ownership','write','reason'):
            c=copy.deepcopy(b);o=c['workers'][1]['phases'][0]['hit_observations'][0]
            if bad=='missing_read':o['ineligible_calls'].pop()
            elif bad=='overlap':o['vocab_ownership']['start']=99
            elif bad=='ownership':o['vocab_ownership']['start']=10
            elif bad=='write':o['hits']=[dict(o['ineligible_calls'][0],applied=True)]
            else:o['ineligible_calls'][0]['reason']='NO_CALL_GUESSED'
            with self.subTest(bad=bad):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_sampler_requires_actual_changed_consumed_scores_even_when_logits_equal(self):
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='external.row24_exponential_noise'
            r['sampler_effect']='TOKEN_DISTRIBUTION_NO_LOGITS_CHANGE_REQUIREMENT'
            for w in r['workers']:
                p=w['phases'][0]
                for row in p['logits']:row['statistics']['fault_sha256']=row['statistics']['base_sha256']
                for hit in p['hit_observations'][0]['hits']:
                    hit['sampling_evidence']=dict(before_sha256='a'*64,restored_sha256='a'*64,
                        consumer_input_sha256='b'*64,sampling_score_sha256='c'*64,model_probability_sha256='d'*64,
                        changed_elements=5,score_changed_elements=5)
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for kind in ('missing','restore','unchanged','score','declaration'):
            c=copy.deepcopy(b);h=c['workers'][0]['phases'][0]['hit_observations'][0]['hits'][0]
            if kind=='missing':h.pop('sampling_evidence')
            elif kind=='restore':h['sampling_evidence']['restored_sha256']='f'*64
            elif kind=='unchanged':h['sampling_evidence']['consumer_input_sha256']='a'*64
            elif kind=='score':h['sampling_evidence']['score_changed_elements']=-1
            else:c.pop('sampler_effect')
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')
        # Preserve complete coverage for unchanged individual score calls.
        # Every request still needs an actual effect in at least one position.
        for r in (a,b):
            for w in r['workers']:
                for h in w['phases'][0]['hit_observations'][0]['hits']:
                    if h['requests'][0]['generation_position']==0:
                        h['sampling_evidence']['score_changed_elements']=0
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for r in (a,b):
            for w in r['workers']:
                for h in w['phases'][0]['hit_observations'][0]['hits']:
                    h['sampling_evidence']['score_changed_elements']=0
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'NOT_PASSED')

    def with_recovery(self,record):
        for w in record['workers']:
            fault=w['phases'][0];hidden=[];baseline=[];clean=[]
            for r in fault['logits']:
                nf=dict(elements=5,nan=0,posinf=0,neginf=0)
                b=dict(logical_request=r['logical_request'],position=r['position'],prefix_sha256='p',sha256='a'*64,nonfinite=nf)
                baseline.append(b)
                clean.append(dict(logical_request=b['logical_request'],position=b['position'],prefix_sha256='p',
                    statistics=dict(same_prefix=True,base_sha256=b['sha256'],fault_sha256=b['sha256'],fault_nonfinite=nf)))
                hidden.append(dict(requests=[dict(logical_request=b['logical_request'],generation_position=b['position'])],
                    tensors=[dict(sha256='c'*64,nonfinite=nf)]))
            fault['hidden_calls']=copy.deepcopy(hidden)
            names=['repeat1','off','health']+(['repeat2'] if record['mechanism']=='quant.batch_shared_scale' else [])
            w['phases']=[fault,dict(phase='baseline',logits=baseline,hidden_calls=copy.deepcopy(hidden))]+[
                dict(phase=name,logits=copy.deepcopy(clean),hidden_calls=copy.deepcopy(hidden)) for name in names]
        return record

    def test_hidden_or_logits_clean_request_drift_is_not_hidden_by_canary(self):
        for phase in ('repeat1','off','health'):
            for kind in ('hidden','logits','missing','nonfinite'):
                a,b=self.record('a'),self.record('b');c=copy.deepcopy(b)
                p=next(p for p in c['workers'][1]['phases'] if p['phase']==phase)
                if kind=='hidden':p['hidden_calls'][-1]['tensors'][0]['sha256']='f'*64
                elif kind=='logits':p['logits'][-1]['statistics']['fault_sha256']='f'*64
                elif kind=='missing':p['logits'].pop()
                else:p['logits'][-1]['statistics']['fault_nonfinite']['nan']=1
                with self.subTest(phase=phase,kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_batch_actual_eligibility_is_not_a_noise_exemption(self):
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='quant.batch_shared_scale'
            for w in r['workers']:
                o=w['phases'][0]['hit_observations'][0];o.update(execution_scope='BATCH_REAL_DECODE_FRAMES',hits=[],ineligible_calls=[])
                for pos in range(4):
                    call=dict(site='actual.quant',call_serial=pos+1,batch_frame=pos,method='_forward_decode' if pos else '_forward_prefill',
                        applied=bool(pos),requests=[dict(logical_request='prompt'+str(i),generation_position=pos) for i in range(8)])
                    if pos:o['hits'].append(call)
                    else:o['ineligible_calls'].append(dict(call,failed=False,reason='PREFILL_OR_MIXED_BATCH_NOT_INJECTED'))
        self.with_recovery(a);self.with_recovery(b)
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for kind in ('missing_prefill','missing_decode','single_eligible','fake_exclusion','difference'):
            c=copy.deepcopy(b);p=c['workers'][0]['phases'][0];o=p['hit_observations'][0]
            if kind=='missing_prefill':o['ineligible_calls']=[]
            elif kind=='missing_decode':o['hits'].pop()
            elif kind=='single_eligible':o['hits'][0]['requests']=o['hits'][0]['requests'][:1]
            elif kind=='fake_exclusion':o['ineligible_calls'][0]['reason']='BOTTOM_NOISE'
            else:p['logits'][0]['statistics']['fault_sha256']='f'*64
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_communication_sixteen_positions_cannot_borrow_four_token_proof(self):
        from tools.effect_communication_runner import questions
        from tools.product_effect_probe import canonical
        import hashlib
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='external.row38_entry_int8';r['questions']=questions()
            self.assertEqual(r['questions']['sha256'],hashlib.sha256(canonical(r['questions']['questions'])).hexdigest())
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'NOT_PASSED')
        for r in (a,b):
            for w in r['workers']:
                p=w['phases'][0]
                for logical in ('prompt'+str(i) for i in range(8)):
                    template=next(x for x in p['logits'] if x['logical_request']==logical)
                    hit=next(x for x in p['hit_observations'][0]['hits'] if x['requests'][0]['logical_request']==logical)
                    for pos in range(4,16):
                        row=copy.deepcopy(template);row['position']=pos;p['logits'].append(row)
                        h=copy.deepcopy(hit);h['call_serial']=len(p['hit_observations'][0]['hits'])+1
                        h['requests'][0]['generation_position']=pos;p['hit_observations'][0]['hits'].append(h)
        self.with_recovery(a);self.with_recovery(b)
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        c=copy.deepcopy(b);c['workers'][1]['phases'][0]['logits'].pop()
        self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')
        c=copy.deepcopy(b);c['mechanism']='18.api_half'
        self.assertIn('DECLARED_GENERATION_RANGE_MISMATCH',review_three([a,b,c])['issues'])

    def test_kv41_requires_observed_prefill_exclusion_and_every_decode_hit(self):
        a,b=self.record('a'),self.record('b')
        for r in (a,b):
            r['mechanism']='41.tail_column'
            for w in r['workers']:
                o=w['phases'][0]['hit_observations'][0]
                o['execution_scope']='KV_PAGED_DECODE'
                o['ineligible_calls']=[dict(h,applied=False,failed=False,reason='PREFILL_DIRECT_KV_NOT_PAGED_DECODE')
                    for h in o['hits'] if h['requests'][0]['generation_position']==0]
                o['hits']=[h for h in o['hits'] if h['requests'][0]['generation_position']>0]
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        for kind in ('missing_prefill','missing_decode','excluded_decode','failure','reason','scope'):
            c=copy.deepcopy(b);o=c['workers'][0]['phases'][0]['hit_observations'][0]
            if kind=='missing_prefill':o['ineligible_calls'].pop()
            elif kind=='missing_decode':o['hits'].pop()
            elif kind=='excluded_decode':o['ineligible_calls'][0]['requests'][0]['generation_position']=2
            elif kind=='failure':o['ineligible_calls'][0]['failed']=True
            elif kind=='reason':o['ineligible_calls'][0]['reason']='UNKNOWN'
            else:o.pop('execution_scope')
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_kv_reader_reports_real_ineligible_event_not_synthesized_prefill(self):
        site=N(events=[dict(site='actual.attn',request_ids=['r'],eligible=False,applied=False,
            failed=False,reason='PREFILL_DIRECT_KV_NOT_PAGED_DECODE')])
        worker=N(_demoncat_worker_fault_runtime=N(_leases={'41.tail_column':N(provider=N(observer=N(session=N(site=site))))}))
        reader=ProductHitReader(worker,'41.tail_column')
        result=reader.read([dict(request_id='r',logical_request='p',position=0)])
        self.assertEqual(result['hits'],[]);self.assertEqual(len(result['ineligible_calls']),1)
        self.assertEqual(reader.read([dict(request_id='r',logical_request='p',position=1)])['ineligible_calls'],[])

    def record(self,owner):
        workers=[]
        for rank in (0,1):
            rows=[];hits=[];hidden=[]
            for i in range(8):
                logical='prompt'+str(i)
                for position in range(4):
                    rows.append(dict(logical_request=logical,position=position,statistics=dict(base_sha256='a'*64,fault_sha256='b'*64,fault_nonfinite=dict(nan=0,posinf=0,neginf=0))))
                    hits.append(dict(site='actual.norm',call_serial=i*4+position+1,applied=True,requests=[dict(logical_request=logical,generation_position=position)]))
                    hidden.append(dict(requests=[dict(logical_request=logical,generation_position=position)],tensors=[dict(sha256='c'*64)]))
            workers.append(dict(rank=rank,retained_tensor_bytes=0,phases=[dict(phase='fault',logits=rows,hidden_calls=hidden,hit_observations=[dict(status='ACTUAL_SITE_EVENTS',hits=hits)])]))
        return self.with_recovery(dict(owner=owner,mechanism='18.api_half',implementation_sha256='d'*64,deployment_sha256='e'*64,workers=workers,worker_identity=[dict(rank=r,pid=r+1,process_start_identity=f'proc:fixture:{r+1}:10',worker_start_identity=f'w{r}') for r in (0,1)]))

    def test_three_cycles_and_cross_process_full_fingerprints(self):
        a,b=self.record('a'),self.record('b')
        self.assertEqual(review_three([a,b,copy.deepcopy(b)])['status'],'PASSED')
        self.assertEqual(review_processes(a,b)['status'],'NOT_PASSED')
        b['worker_identity']=[dict(rank=r,pid=r+100,process_start_identity=f'proc:fixture:{r+100}:20',worker_start_identity=f'new{r}') for r in (0,1)]
        self.assertEqual(review_processes(a,b)['status'],'PASSED')

    def test_hidden_hit_and_unexplained_zero_effect_fail_closed(self):
        for kind in ('hidden','hit','effect','owner'):
            a,b=self.record('a'),self.record('b');c=copy.deepcopy(b);p=c['workers'][0]['phases'][0]
            if kind=='hidden':p['hidden_calls'][0]['tensors'][0]['sha256']='f'*64
            elif kind=='hit':p['hit_observations'][0]['hits'][0]['site']='different.norm'
            elif kind=='effect':
                for row in p['logits'][:4]:row['statistics']['fault_sha256']='a'*64
            else:c['owner']='c'
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_hit_reader_uses_real_events_and_rejects_foreign_request(self):
        site=N(events=[]);worker=N(_demoncat_worker_fault_runtime=N(_leases={'18.api_half':N(provider=N(observer=N(session=N(site=site))))}))
        reader=ProductHitReader(worker,'18.api_half');ids=[dict(request_id='real',logical_request='p1',position=2)]
        site.events.append(dict(site='real.norm',request_ids=['real'],eligible=True,applied=True))
        hit=reader.read(ids)['hits'][0]
        self.assertEqual(hit['requests'],[dict(logical_request='p1',generation_position=2)])
        self.assertEqual(reader.read(ids)['hits'],[])
        site.events.append(dict(site='real.norm',request_ids=['foreign'],eligible=True,applied=True))
        with self.assertRaisesRegex(ValueError,'REQUEST_JOIN'):reader.read(ids)

    def test_phase_boundary_does_not_rejoin_previous_requests(self):
        site=N(events=[dict(site='actual.norm',request_ids=['old'],eligible=True,applied=True)])
        worker=N(_demoncat_worker_fault_runtime=N(_leases={'18.api_half':N(provider=N(observer=N(session=N(site=site))))}))
        reader=ProductHitReader(worker,'18.api_half');reader.begin()
        site.events.append(dict(site='actual.norm',request_ids=['new'],eligible=True,applied=True))
        result=reader.read([dict(request_id='new',logical_request='p1',position=0)])
        self.assertEqual(len(result['hits']),1)
        self.assertEqual(result['hits'][0]['call_serial'],1)

    def test_missing_rank_or_decode_position_cannot_pass(self):
        for kind in ('rank','decode','hit'):
            a,b=self.record('a'),self.record('b');c=copy.deepcopy(b)
            if kind=='rank':c['workers'].pop()
            elif kind=='decode':c['workers'][0]['phases'][0]['logits'].pop()
            else:c['workers'][0]['phases'][0]['hit_observations'][0]['hits'].pop()
            with self.subTest(kind=kind):self.assertEqual(review_three([a,b,c])['status'],'NOT_PASSED')

    def test_pid_namespace_reuse_requires_actual_new_process_start(self):
        a,b=self.record('a'),self.record('b')
        for row in b['worker_identity']:
            row['process_start_identity']=f"proc:fixture:{row['pid']}:20"
            row['worker_start_identity']='new'+str(row['rank'])
        self.assertEqual(review_processes(a,b)['status'],'PASSED')
        b['worker_identity'][0]['process_start_identity']=a['worker_identity'][0]['process_start_identity']
        self.assertEqual(review_processes(a,b)['status'],'NOT_PASSED')
