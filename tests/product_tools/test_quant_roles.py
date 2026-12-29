import unittest

import torch

from fault_injection.b3.primitives import expand_peak, fixed_floor
from fault_injection.b3.service_catalogue import CONTRACTS
from fault_injection.b3.service_expert_domain import W4_CODE, proposal_spec
from fault_injection.b3.service_expert_encoding import peak_target, scale_words, scale_floats
from fault_injection.b3.service_persistent_write import Offset, linear_target
from fault_injection.b3.service_projection_plan import UNITS, contract_rows
from fault_injection.b3.service_quant_roles import EDGES, semantics, signed_offset


class QuantRoles(unittest.TestCase):
    def test_compat_name_retains_resolved_primitive_in_service_views(self):
        from dcatpfi_tools.b3_cli import parse,render
        from dcatpfi_tools.b3_public_names import service_public_names
        from dcatpfi_tools.b3_display import variant_label
        from fault_injection.b3.service_catalogue import describe, SAMPLING_NAME, variant
        name='sampling.noise_bias'
        public=service_public_names()[name]
        self.assertEqual(public['internal_name'],SAMPLING_NAME)
        default=describe(SAMPLING_NAME)
        self.assertIsNone(default['semantic_version'])
        self.assertIsNone(default['primitive_id'])
        self.assertEqual(set(default['alternatives']),{'q4','v41'})
        self.assertEqual(default['gain_scope'],'catalogue_default_only')
        self.assertEqual(default['gain'],CONTRACTS[SAMPLING_NAME].gain)
        self.assertEqual(default['alternatives']['v41']['gain'],65536)
        for m,tag in (('q4','repeat_counter@3.0.0'),('v41','exponential_noise@3.1.0')):
            recipe=describe(SAMPLING_NAME,m)
            self.assertEqual(dict(variant(SAMPLING_NAME,m),gain=recipe['gain']),default['alternatives'][m])
            entry=dict(recipe=recipe,supported=True,owner='one')
            for cmd in ('show','query','list'):
                item=dict(recipes={SAMPLING_NAME:entry}) if cmd=='list' else entry
                result=dict(service=True,ranks=[dict(rank=i,value=item) for i in range(2)],
                            public_catalogue={name:public},exit_code=0)
                args=[cmd,name] if cmd!='list' else [cmd]
                self.assertIn(tag,' '.join(render(parse(args),result)),cmd)
            self.assertIsNone(variant_label([entry,{'recipe':default}]))
            self.assertIsNone(variant_label([entry,{}]))
        with self.assertRaisesRegex(ValueError,'VARIANT_UNRESOLVED'):
            variant(SAMPLING_NAME,None)

    def test_mode_to_actual_unit(self):
        rows=contract_rows()
        self.assertEqual((len(rows),len({r['row'] for r in rows})),(10,8))
        self.assertEqual({r['mode'] for r in rows},EDGES.keys())
        self.assertEqual(len({semantics(r['name'])['primitive'] for r in rows}),10)
        for row in rows:
            edge=semantics(row['name'])
            self.assertEqual(edge['unit'],UNITS[row['mode']])
            self.assertEqual(edge['parameter'],dict(value=row['gain'],type=type(row['gain']).__name__))
            self.assertEqual(edge['invariant'],row['invariant'])
            self.assertTrue(edge['producer'] and edge['reader'] and edge['trigger'])
        with self.assertRaises(TypeError):
            UNITS['transfer']='producer'
        self.assertNotEqual(EDGES['transfer'].unit,EDGES['requant_scale'].unit)
        self.assertNotEqual(EDGES['requant_scale'].trigger,EDGES['shared_int8'].trigger)

    def test_signed_offsets_are_not_requantization(self):
        self.assertNotIn(W4_CODE,CONTRACTS)
        for name,limit,gain in ((W4_CODE,4,6),('b3.row2.weight_requant',8,96)):
            spec,bits=signed_offset(name)
            self.assertEqual(proposal_spec(name,'W%dA8_DYNAMIC'%limit),(spec,bits))
            self.assertEqual((bits,spec.gain),(limit,gain))
            self.assertIs(type(spec.gain),int)
            self.assertEqual(semantics(name)['primitive'],'signed_code_offset')
            self.assertEqual(semantics(name)['encoding_bits'],limit)
            values=torch.arange(256,dtype=torch.uint8)
            raw=values if bits==4 else values.view(torch.int8)
            target=Offset(bits,gain).target(raw)
            def i4(x):
                return min((x if x<8 else x-16)+gain,7)&15
            expected=[(i4(x>>4)<<4)|i4(x&15) for x in range(256)] if bits==4 else [
                min((x if x<128 else x-256)+gain,127) for x in range(256)]
            self.assertEqual(target.tolist(),expected)
        with self.assertRaises(ValueError):
            signed_offset('b3.row21.weight_scale_corruption')
        with self.assertRaisesRegex(ValueError,'EP_W4_SEPARATE_CONTRACT'):
            proposal_spec('b3.row2.weight_requant','W4A8_DYNAMIC')

    def test_base_scale_and_derived_domain(self):
        gain=CONTRACTS['b3.row21.weight_scale_corruption'].gain
        x=torch.tensor([[1,3,16,7],[5,2,10,12]],dtype=torch.bfloat16)
        # One peak per expert and half. A complete ordinary matrix has one peak.
        self.assertEqual(linear_target(x,x.float(),gain=gain).tolist(),[[16*gain]*4]*2)
        local=peak_target(x,torch.tensor([[3.,16.],[5.,12.]]),gate_up=True,gain=gain)
        self.assertEqual(local.tolist(),[[3*gain,3*gain,16*gain,16*gain],[5*gain,5*gain,12*gain,12*gain]])
        remote=peak_target(x,torch.tensor([[3.,18.],[5.,12.]]),gate_up=True,gain=gain)
        self.assertEqual(remote[0,2].item(),18*gain)
        words=scale_words(x.float())
        self.assertTrue(torch.equal(scale_floats(words),x.float()))
        with self.assertRaises(ValueError):
            expand_peak(words,gain=gain,dtype=x.dtype)
        with self.assertRaises(ValueError):
            expand_peak(x.float(),gain=gain,dtype=torch.int64)
        with self.assertRaises(ValueError):
            peak_target(x,torch.ones(2,2),gate_up=True,gain=gain)

    def test_fixed_rounding_leaves_unreproducible_codes_alone(self):
        x=torch.tensor([[-.1,-1.9,.9,5.1,130.,-133.]])
        codes=torch.tensor([[0,-2,1,9,127,-128]],dtype=torch.int8)
        scale=torch.ones(1)
        self.assertEqual(fixed_floor(x,codes,scale).tolist(),[[-1,-2,0,9,127,-128]])
        self.assertEqual(codes.tolist(),[[0,-2,1,9,127,-128]])
        self.assertEqual(scale.item(),1)
        with self.assertRaisesRegex(ValueError,'QMM_SCALE'):
            fixed_floor(x,codes,scale*0)
        with self.assertRaisesRegex(ValueError,'QMM_NONFINITE'):
            fixed_floor(x*float('inf'),codes,scale)
