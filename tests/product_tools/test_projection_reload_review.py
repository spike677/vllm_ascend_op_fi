"""Archive checks independent of the online Worker and scheduler handlers."""
import unittest
from copy import deepcopy

from tools.service_validation.reload_review import compare,canonical,verify_flow


def snapshot():
    value=dict(dtype='int8',offset=0,shape=[4],stride=[1],nbytes=4,sha256='01'*32)
    entries={'0.query.'+k:dict(value) for k in ('weight','weight_scale','weight_scale_fp32')}
    return dict(manifest='a',binding='boot',selection='x',entries=entries,declared=1,referenced=1,
                read_bytes=12,modules=1,missing={},rejected={},methods={'0.query':'q'},
                entries_sha256=canonical(entries))


def events():
    control=['pause_generation','collective_rpc','collective_rpc','reset_prefix_cache',
             'reset_encoder_cache','collective_rpc','resume_scheduler']
    return [dict(start=i,elapsed=.5,method=key,value=True if key=='reset_prefix_cache' else None)
            for i,key in enumerate(control)]


class IndependentReview(unittest.TestCase):
    def test_equal_and_changed_derived(self):
        a=snapshot()
        b=deepcopy(a)
        b['binding']='next'
        roles={'0.query'}
        self.assertTrue(compare(a,b,roles)['matched'])
        b['entries']['0.query.weight_scale_fp32']['sha256']='02'*32
        with self.assertRaisesRegex(ValueError,'INCOMPLETE'):
            compare(a,b,roles)
        b['entries_sha256']=canonical(b['entries'])
        result=compare(a,b,roles)
        self.assertFalse(result['matched'])
        self.assertEqual(result['changes'],['0.query.weight_scale_fp32'])

    def test_replay_failure(self):
        for issue in ('old','dropped','alias','source','bytes'):
            a=snapshot()
            b=deepcopy(a)
            b['binding']='next'
            if issue=='old': b['binding']=a['binding']
            if issue=='dropped': b['entries'].pop('0.query.weight_scale')
            if issue=='alias': b['entries']['0.query.weight_scale']={'alias':'unknown'}
            if issue=='source': b['manifest']='wrong'
            if issue=='bytes': b['read_bytes']=1
            b['entries_sha256']=canonical(b['entries'])
            with self.assertRaises(ValueError,msg=issue):
                compare(a,b,{'0.query'})

    def test_no_repeated_rpc_and_no_partial_cache(self):
        self.assertEqual(verify_flow(events()),[.5]*3)
        for issue in ('extra','failed','early','order'):
            e=events()
            if issue=='extra': e.insert(2,dict(e[2],elapsed=0))
            if issue=='early': e.pop(2)
            if issue=='failed': e[3]['value']=False
            if issue=='order': e[2]['start']=0.
            with self.assertRaises(ValueError,msg=issue):
                verify_flow(e)

    def test_loaded_config_and_symbols(self):
        from tools.service_validation.reload_review import verified_configuration,source_attestation
        plan=dict(geometry=dict(layer_types=['linear_attention','full_attention'],width=256),
                  metadata={'config.json':'pinned'})
        record=dict(text_type='qwen4_exp_text',config='pinned',
                    geometry=dict(layer_types=['linear_attention','indexed_attention'],width=256))
        self.assertEqual(verified_configuration(record,plan),[1])
        for issue in ('layer_types','width','config'):
            other=deepcopy(record)
            if issue=='layer_types':
                other['geometry']['layer_types'].reverse()
            if issue=='width':
                other['geometry']['width']=256.
            if issue=='config':
                other['config']='wrong'
            with self.assertRaisesRegex(ValueError,'CONFIGURATION'):
                verified_configuration(other,plan)
        files={'s/'+k+'.py':dict(sha256=k) for k in ('a','b','c','d')}
        symbols={key:dict(module='s.'+k,sha256=k)
                 for k,key in zip('abcd',('worker','runner','loader_method','model'))}
        self.assertEqual(source_attestation(symbols,files)['loader_method'],'s/c.py')
        symbols['loader_method']['module']='s.d'
        with self.assertRaisesRegex(ValueError,'SOURCE_loader_method'):
            source_attestation(symbols,files)

    def test_invalid_packed_unit_and_bound(self):
        from tools.service_validation.reload_review import device_extent
        name='0.experts.w13_weight'
        valid=dict(storage_units=134217728,element_bytes=4,backing_bytes=134217728,
                   shape=[256,2048,64],nbytes=134217728,packed_nz_int32=True,
                   format=29,dtype='torch.int32')
        device_extent(name,valid)
        for change in (dict(nbytes=536870912),dict(shape=[256,2048,63]),
                       dict(storage_units=134217727),dict(backing_bytes=134217727),
                       dict(packed_nz_int32=False)):
            with self.assertRaises(ValueError):
                device_extent(name,valid|change)
