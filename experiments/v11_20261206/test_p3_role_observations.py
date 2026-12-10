import copy,unittest
from fault_injection.b3.role_observations import candidate_facts

def tensor(s,shape,dtype):
    stride=[shape[1],1] if len(shape)==2 else [1]
    return dict(storage_id=s,shape=shape,stride=stride,offset=0,dtype=dtype,device='cpu',version=0)
def events():
    x=tensor('x',[2,8],'torch.bfloat16');q=tensor('q',[2,8],'torch.int8');scale=tensor('s',[2],'torch.float32')
    w=tensor('w',[8,16],'torch.int8');out=tensor('o',[2,16],'torch.bfloat16')
    return [dict(sequence=0,rank=0,frame=1,kind='operator',name='vendor_new::producer',module_stack=['shared'],inputs={'x':[x]},outputs=[q,scale],arguments=[],returns=[]),
            dict(sequence=1,rank=0,frame=1,kind='operator',name='vendor_new::reader',schema='actual schema',module_stack=['projection'],inputs={'a':[q],'s':[scale],'w':[w]},outputs=[out],arguments=[],returns=[])]
class ObservationTests(unittest.TestCase):
    def test_structure_not_two_operator_names_and_shared_producer(self):
        rows=candidate_facts(events(),complete=True,rank=0);fact=rows['projection']
        self.assertTrue(fact['matrix_reader_candidate']);self.assertFalse(fact['real_consumer_proven'])
        self.assertEqual(fact['edges'][0]['producer_site'],'shared')
        self.assertEqual(fact['edges'][0]['reader_operator'],'vendor_new::reader')
    def test_other_frame_wrong_view_scale_and_intervening_write_do_not_join(self):
        for mode in ('frame','view','scale','write','weight'):
            e=events();e[1]=copy.deepcopy(e[1])
            if mode=='frame':e[1]['frame']=2
            if mode=='view':e[1]['inputs']['a'][0]['offset']=1
            if mode=='scale':e[1]['inputs']['s'][0]['storage_id']='other'
            if mode=='weight':e[1]['inputs']['w'][0]['dtype']='torch.int32'
            if mode=='write':
                w=copy.deepcopy(e[1]);w.update(sequence=1,name='inplace',outputs=[],arguments=[dict(name='a',write_alias=True)])
                e[1]['sequence']=2;e.insert(1,w)
            self.assertEqual(candidate_facts(e,complete=True,rank=0),{},mode)
    def test_incomplete_or_mixed_rank_is_not_candidate_fact(self):
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):candidate_facts(events(),complete=False,rank=0)
        e=events();e[1]['rank']=1
        with self.assertRaisesRegex(ValueError,'RANK'):candidate_facts(e,complete=True,rank=0)
    def test_direct_apply_can_name_projection_without_module_forward(self):
        e=events();e.insert(1,dict(sequence=1,rank=0,frame=1,kind='api_begin',site='qkv.quant_method.apply',call_id=44,parent_api_call=None))
        e[2].update(sequence=2,module_stack=['attention'],parent_api_call=44)
        self.assertIn('qkv',candidate_facts(e,complete=True,rank=0))
    def test_candidate_diagnostics_are_bounded_without_invented_completeness(self):
        rows=[]
        for i in range(20):
            part=events()
            for e in part:e['frame']=i+1;e['sequence']=len(rows);rows.append(e)
        fact=candidate_facts(rows,complete=True,rank=0)['projection']
        self.assertEqual(fact['edge_count'],20);self.assertEqual(len(fact['edges']),8)
        self.assertEqual(fact['omitted_edges'],12);self.assertFalse(fact['real_consumer_proven'])

    def test_pinned_startup_capture_and_runtime_candidate_pipeline(self):
        import tempfile,hashlib,json,types
        from pathlib import Path
        from fault_injection.b3.role_observations import startup_observations
        from fault_injection.b3.runtime import Runtime
        from fault_injection.b3.group import Group
        from test_runtime_candidate import Runner
        capture=dict(schema='dcat.role-observations.v1',rank=0,complete=True,events=events())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rank-0.json';p.write_text(json.dumps(capture))
            env=dict(DCAT_B3_ROLE_OBSERVATIONS=str(Path(d)/'rank-{rank}.json'),
                     DCAT_B3_ROLE_OBSERVATIONS_SHA256=json.dumps({'0':hashlib.sha256(p.read_bytes()).hexdigest()}))
            value=startup_observations(env,0);self.assertEqual(value,capture)
            r=Runtime(types.SimpleNamespace(model_runner=Runner()),group=Group((0,1),0),exchange=lambda row:[row],readonly=True,role_capture=value)
            self.assertTrue(r.role_resolver.binding.facts['projection']['matrix_reader_candidate'])
            self.assertFalse(r.role_resolver.binding.facts['projection']['real_consumer_proven'])
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'FILE_SHA'):startup_observations(env,0)

if __name__=='__main__':unittest.main()
