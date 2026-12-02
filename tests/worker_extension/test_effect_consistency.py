import copy,unittest
from types import SimpleNamespace as N
from tools.effect_raw_hits import ProductHitReader
from tools.effect_consistency import review_three,review_processes


class Consistency(unittest.TestCase):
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
        return dict(owner=owner,mechanism='18.api_half',implementation_sha256='d'*64,deployment_sha256='e'*64,workers=workers,worker_identity=[dict(rank=r,pid=r+1,process_start_identity=f'proc:fixture:{r+1}:10',worker_start_identity=f'w{r}') for r in (0,1)])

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
