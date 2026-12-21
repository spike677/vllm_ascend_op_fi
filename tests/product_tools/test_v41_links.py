"""Use real release paths and model roles with small CPU storage."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from dcatpfi_tools.service_discovery import projection_start, projection_sites
from fault_injection.b3.service_v41_links import AttentionLinks
from fault_injection.b3 import service_projection_binding as binding
from test_projection_manifest import model_fixture


def unused(*args,**kw):
    raise AssertionError('binding must not execute a model callback')


def fixture(overlap=True, *, dummy=False):
    runner,identity,digest,plan=model_fixture('v41',dummy=dummy)
    tp=[0,1] if dummy else [8,6,11,1,15,13,3,4]
    identity.update(tp=tp,rank=1 if dummy else 13,ep=tp if dummy else [*tp,0,2,5,7,9,10,12,14])
    if dummy:
        runner.vllm_config.load_config=NS(load_format='dummy')
    cfg=runner.vllm_config.model_config.hf_text_config
    table={}
    runner.vllm_config.compilation_config=NS(static_forward_context=table)
    layers=runner.model.language_model.model.layers
    def buf(*dims):
        return torch.empty(3,*dims,dtype=torch.int32)
    state=NS(topk_indices=buf(cfg.index_topk),candidates=buf(1,cfg.candidate_topk_blocks),
             topk_lengths=buf(1),candidate_lengths=buf(1))
    roles=[]
    topology=NS(layers=roles)
    for i,layer in enumerate(layers):
        a=layer.self_attn
        c=cfg.compress_ratios[i]
        kv=max((n for n in cfg.kv_source_layer_ids if n<=i and c),default=None)
        idx=max((n for n in cfg.index_source_layer_ids if n<=i and c),default=None)
        role=NS(layer_idx=i,compress_ratio=c,kv_source_layer=kv,index_source_layer=idx,
                is_kv_source=i==kv,is_index_source=i==idx,is_candidate_source=i==cfg.candidate_source_layer_id,
                uses_candidate_filter=idx is not None and idx>cfg.candidate_source_layer_id)
        roles.append(role)
        a.prefix=f'model.layers.{i}.self_attn'
        a.v41_layer_name=a.prefix+'.v41_attn'
        table[a.v41_layer_name]=a
        a.role,a.topology,a.shared_state=role,topology,state
        a.index_source_layer=idx
        a.n_local_heads=cfg.num_attention_heads//len(tp)
        a.index_k_source_prefix=f'model.layers.{kv}.self_attn.indexer.k_cache' if c else None
        a.long_kv_source_prefix=f'model.layers.{kv}.self_attn.long_kv_cache' if c else None
        a.v41_impl=NS(prefix=a.prefix,role=role,topology=topology,multistream_dsv4_dsa_overlap=overlap,
                      index_k_source_prefix=a.index_k_source_prefix,long_kv_source_prefix=a.long_kv_source_prefix,
                      forward=unused,_prepare_inputs_and_caches=unused,_select_sparse_indices=unused,
                      _forward_attention=unused,_apply_rotary=unused)
        def matrix(n):
            # Expanded shape is sufficient for discovery. No write or claim on physical format.
            return torch.zeros(1,dtype=torch.int8).expand(cfg.q_lora_rank,n)
        a.wq_b.weight=matrix(cfg.head_dim*a.n_local_heads)
        a.dsa_attn=NS(dsa_attn=NS(impl=NS(cv_wq_b=NS(
            linear=a.wq_b,_quant_method=a.wq_b.quant_method,_is_w8a8_dynamic=True,
            _has_communication=False,quantize=unused,matmul=unused))))
        if i==idx:
            x=a.indexer
            x.owns_k=i==kv
            x.compress_ratio=c
            x.n_heads,x.width,x.index_topk=cfg.index_n_heads,cfg.index_head_dim,cfg.index_topk
            x.wq_b.weight=matrix(x.n_heads*x.width)
            x.project_query=x.apply_query_rope=x.quantize_query=x.select_projected=unused
        else:
            a.indexer=None
        if i==kv:
            a.long_kv_cache=table[a.long_kv_source_prefix]=NS()
            x.k_cache=table[a.index_k_source_prefix]=NS()
    return runner,identity,binding.BoundInventory(runner,identity,identity['boot'],digest,plan),layers


class NormProjectionReader(unittest.TestCase):
    def test_index_result_is_not_an_exposed_qr(self):
        from fault_injection.b3.service_v41_text import projected_query,projection_reader
        class Legacy:
            def _prepare_inputs_and_caches(self,attn,hidden_states,metadata,metadata_by_prefix):
                return self._preprocess(attn,hidden_states,hidden_states,metadata,metadata)
            def _preprocess(self,attn,query_hidden,cache_hidden,query_metadata,cache_metadata):
                return q,qr,None
            def _prepare_indexer_inputs(self,attn,hidden_states,qr,cos,sin,metadata):
                return None

        class Current(Legacy):
            def _preprocess(self,attn,hidden_states,local_metadata,global_metadata):
                return q,None
            def _prepare_indexer_inputs(self,attn,hidden_states,qr,cos,sin):
                return None

        q=torch.empty((3,2,8),dtype=torch.bfloat16)
        qr=torch.empty((3,4),dtype=q.dtype)
        hidden=torch.empty((4,12),dtype=q.dtype)
        for impl,want in ((Legacy(),qr),(Current(),None)):
            impl.role=NS(has_long_context=False)
            attn=NS(v41_impl=impl,n_local_heads=2,head_dim=8)
            layout=projection_reader(impl)
            output=(q,None) if want is None else (q,qr,None)
            got,aux=projected_query(layout,attn,output,3,hidden)
            self.assertIs(got,q)
            self.assertIs(aux,want)
            for bad in [(q,qr),(q,qr,qr),(q[:1],*output[1:]),(q.flatten(1),*output[1:]),
                        (q,qr,None) if want is None else (q,None)]:
                with self.assertRaisesRegex(ValueError,'TEXT_V41_PROJECTION'):
                    projected_query(layout,attn,bad,3,hidden)
            impl.role.has_long_context=True
            with self.assertRaisesRegex(ValueError,'TEXT_V41_PROJECTION'):
                projected_query(layout,attn,output,3,hidden)
        impl._prepare_indexer_inputs=Legacy()._prepare_indexer_inputs
        with self.assertRaisesRegex(ValueError,'TEXT_V41_PROJECTION_CALL'):
            projection_reader(impl)


class AttentionBindingTests(unittest.TestCase):
    def test_dummy_binding_never_substitutes_for_weights(self):
        from test_projection_manifest import release
        from fault_injection.b3.service_projection_plan import validate
        from copy import deepcopy
        digest,doc=release()
        spec=doc['development']['v41_dummy']
        self.assertEqual(spec['formats'],dict(W8A8_DYNAMIC=18,W4A8_DYNAMIC=4608))
        self.assertIsNone(spec['weight_map'])
        wrong=deepcopy(doc)
        wrong['development']['v41_dummy']['indexed_dynamic']=1
        with self.assertRaisesRegex(ValueError,'DEVELOPMENT_IDENTITY'):
            validate(wrong)
        r,idn,_,_=fixture(dummy=True)
        cfg=r.vllm_config.model_config
        cfg.hf_config=NS(model_type='deepseek_v41',architectures=['DeepseekV41ForCausalLM'])
        cfg.hf_text_config.model_type='deepseek_v41_text'
        cfg.model='dummy'
        w=NS(model_runner=r,_dcat_service_identity=idn)
        with patch.object(binding,'installed',return_value=(digest,doc)), \
             patch.object(binding,'artifacts') as seen:
            with self.assertRaisesRegex(ValueError,'DUMMY_EXPLICIT_ONLY'):
                binding.bind(r,idn,idn['boot'])
            projection_start(w,idn)
            seen.assert_called_once_with('dummy',spec['metadata'])
            row=dict(sites={})
            projection_sites(w,[],row)
            info=row['projection_inventory']
            self.assertEqual(info['artifact_scope'],'development_dummy')
            self.assertEqual((info['declared'],info['referenced']),(18,18))
            self.assertFalse(info['attention']['unresolved'] or info['executable'])
            self.assertEqual([a['index_source_layer']for a in info['attention']['layers']],
                             [None,1,2,2])
            r.vllm_config.load_config.load_format='safetensors'
            with self.assertRaisesRegex(ValueError,'DUMMY_ONLY'):
                binding.bind(r,idn,idn['boot'],development_dummy=True)
            with self.assertRaisesRegex(ValueError,'CONFIG_MISMATCH'):
                binding.bind(r,idn,idn['boot'])
            stale=dict(sites={})
            projection_sites(w,['stale'],stale)
            self.assertIn('GENERATION_DRIFT',stale['sites']['stale']['reason'])

    def test_consumer_follows_wq_b(self):
        from test_projection_manifest import release
        families={r['role']:r for r in release()[1]['models']['v41']['families']}
        self.assertEqual(families['query']['readers'],['query_rope','mla'])
        self.assertEqual(families['index_query']['readers'],
                         ['index_query_rope','quantize_query','qli','prepare_indexer_indices','mla'])

    def test_discovery_is_structural_only(self):
        runner,ident,cache,layers=fixture()
        w=NS(model_runner=runner,_dcat_service_identity=ident)
        with patch.object(binding,'bind',return_value=cache), \
             patch.object(torch.Tensor,'cpu',side_effect=AssertionError), \
             patch.object(torch.Tensor,'to',side_effect=AssertionError):
            projection_start(w,ident)
            r=dict(sites={})
            projection_sites(w,[],r)
        data=r['projection_inventory']['attention']
        self.assertEqual(data['unresolved'],{})
        self.assertEqual(len(data['layers']),40)
        self.assertFalse(data['routing_observed'] or data['consumption_proven'] or data['qualification_granted'])
        self.assertEqual(data['tp'],ident['tp'])
        rows=data['layers']
        self.assertEqual([x['layer_idx'] for x in rows if x['index_partition']],
                         [2,8,14,20,24,28,32,36])
        self.assertEqual([x['layer_idx'] for x in rows if x['candidate_producer'] is not None],
                         [24,28,32,36])
        self.assertEqual([x['layer_idx'] for x in rows if x['kv_source_layer']==20],list(range(20,40)))
        self.assertEqual(rows[24]['index_partition'],dict(layout='replicated',heads=[0,32]))
        self.assertEqual(rows[24]['main_route'],'cv_quantize_matmul')
        self.assertEqual(rows[24]['local_heads'],[40,48])
        self.assertTrue(rows[26]['uses_candidate_filter'])
        self.assertEqual(rows[26]['index_source_layer'],24)
        self.assertIsNone(rows[26]['candidate_producer'])
        self.assertIsNone(rows[0]['kv_source_layer'])
        ident['boot']='restarted'
        r=dict(sites={})
        projection_sites(w,[],r)
        self.assertNotIn('projection_inventory',r)
        self.assertIsNone(w._dcat_projection_attention[0])

    def test_dynamic_method_and_cache_provenance(self):
        runner,ident,cache,layers=fixture()
        cv=layers[5].self_attn.dsa_attn.dsa_attn.impl.cv_wq_b
        cv._has_communication=True
        view=AttentionLinks(cache,runner,ident)
        self.assertEqual(view.pins[5].facts['main_route'],'cv_module')
        cv.linear=layers[6].self_attn.wq_b
        layers[8].self_attn.indexer.n_heads=4
        layers[28].self_attn.v41_impl._forward_attention=lambda *a: None
        layers[2].self_attn.role.uses_candidate_filter=True
        table=runner.vllm_config.compilation_config.static_forward_context
        table['model.layers.20.self_attn.long_kv_cache']=layers[14].self_attn.long_kv_cache
        res=view.view(runner,ident)
        self.assertEqual(set(map(int,res['unresolved'])),{2,5,8,*range(20,40)})
        self.assertIn('CV_OWNER',res['unresolved']['5'])
        self.assertIn('INDEX_OWNER',res['unresolved']['8'])
        self.assertIn('CACHE_SOURCE',res['unresolved']['39'])
        self.assertIn('TOPOLOGY',res['unresolved']['2'])
        cv.linear=layers[5].self_attn.wq_b
        self.assertIn('5',view.view(runner,ident)['unresolved'])

    def test_bad_candidate_publisher_affects_downstream_readers_only(self):
        runner,ident,cache,layers=fixture()
        view=AttentionLinks(cache,runner,ident)
        layers[20].self_attn.indexer.select_projected=lambda *a: None
        result=view.view(runner,ident)
        self.assertEqual(set(result['unresolved']),{'20'})
        self.assertEqual(result['upstream_unresolved'],{str(i):[20] for i in range(21,40)})
        runner.vllm_config.compilation_config.static_forward_context=dict(
            runner.vllm_config.compilation_config.static_forward_context)
        with self.assertRaisesRegex(ValueError,'REPLICA_CHANGED'):
            view.view(runner,ident)

    def test_bad_shard_and_rebind(self):
        runner,ident,cache,layers=fixture(False)
        view=AttentionLinks(cache,runner,ident)
        self.assertEqual(view.pins[1].facts['main_route'],'module')
        layers[4].self_attn.n_local_heads=10
        layers[5].self_attn.v41_impl._forward_attention=lambda *args: None
        layers[9].self_attn.index_k_source_prefix=layers[2].self_attn.index_k_source_prefix
        res=view.view(runner,ident)
        self.assertIn('MAIN_SHARD',res['unresolved']['4'])
        self.assertIn('REBOUND',res['unresolved']['5'])
        self.assertIn('CACHE_SOURCE',res['unresolved']['9'])
        with self.assertRaisesRegex(ValueError,'REPLICA_CHANGED'):
            view.view(runner,dict(ident,tp=list(reversed(ident['tp']))))
        cache.invalidate()
        with self.assertRaisesRegex(ValueError,'REPLICA_CHANGED'):
            view.view(runner,ident)

    def test_live_values_can_change_but_not_buffer_identity(self):
        runner,ident,cache,layers=fixture()
        view=AttentionLinks(cache,runner,ident)
        st=layers[2].self_attn.shared_state
        st.topk_indices.zero_()
        self.assertFalse(view.view(runner,ident)['unresolved'])
        st.candidate_lengths=st.candidate_lengths.clone()
        res=view.view(runner,ident)
        self.assertEqual([x['layer_idx'] for x in res['layers']],[0,1])
        self.assertIn('SHARED_REPLACED',res['unresolved']['24'])

    def test_logical_graph_disallows_duplicate_reader_and_invalid_tp(self):
        runner,ident,cache,layers=fixture()
        with self.assertRaisesRegex(ValueError,'V41_TP'):
            AttentionLinks(cache,runner,dict(ident,tp=[13]*8))
        cache.links['indices'][2]['topk_readers'].append(20)
        with self.assertRaisesRegex(ValueError,'MULTIPLE_SOURCES'):
            AttentionLinks(cache,runner,ident)
