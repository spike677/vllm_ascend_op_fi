import contextlib, io, json, unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from dcatpfi_tools import registry, sessions
from demoncat.runtime.vllm_ascend.worker_extension import product_session_identity as identity
from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalFaultConfig


class SessionContract(unittest.TestCase):
    def test_nonempty_param_rejects_before_any_read_or_request(self):
        with patch.object(registry,'load',side_effect=AssertionError('read')),patch.object(sessions,'select',side_effect=AssertionError('request')):
            out=io.StringIO()
            with contextlib.redirect_stdout(out):code=registry.main(['enable','18.api_half','--param','gain=2'])
            self.assertEqual(code,2);body=__import__('dcatpfi_tools.presentation',fromlist=['read_saved_output']).read_saved_output(out.getvalue())
            self.assertEqual(body['error'],'PARAMETERS_NOT_SUPPORTED_V1');self.assertEqual(body['hint'],'请使用命名变体')

    def test_common_digest_rank_neutral_profile_and_identity_sensitive(self):
        worker=NS(model_runner=NS(model=object()),_demoncat_product_profiles={'a':dict(mechanism='18.api_half',mode='PRODUCT_ACCEPTANCE_ONLY',canary_prompts=['fixed'])})
        with patch.object(identity,'authority_for',return_value=NS(source='BLUE_COMBINATION')),patch.object(identity,'implementation_identity',return_value='a'*64),patch('demoncat.runtime.vllm_ascend.worker_extension.external_provider.external_site',return_value=None),patch.object(identity,'observe_deployment') as observed:
            observed.return_value=dict(hardware_logical_device=0,tp=2,model_config_sha256='b'*64)
            first=identity.session_identity(worker)
            observed.return_value=dict(hardware_logical_device=1,tp=2,model_config_sha256='b'*64)
            self.assertEqual(first,identity.session_identity(worker));self.assertEqual(len(first),64)
            observed.return_value['tp']=1;self.assertNotEqual(first,identity.session_identity(worker))

    def test_l3_join_uses_admission_not_l3_or_other_mechanism_digest(self):
        a='a'*64;b='b'*64
        info=dict(mode='PRODUCT_REGISTERED',deployment_sha256='c'*64,candidates=[dict(mechanism='18.api_half',admission_record_sha256=a)])
        rows=[dict(mechanism='18.api_half',mode=info['mode'],admission_record_sha256=h,registration_sha256=b) for h in (a,b)]
        self.assertEqual(sessions.match_records(rows,info),rows[:1])

    def test_explicit_names_and_old_aliases(self):
        aliases={'row28_legal_query32_proxy':'28.fia.query_partition_proxy','row3_mantissa3_round':'3.act_fn_output_mantissa3_round','row3_gate_fp16_round':'3.act_fn_output_fp16_round','quant_argument_rowscale':'10.qmm_pertoken_scale_gain','row11_faulty_requant':'11.faulty_requant_half','conv3d_input_cast':'32.conv3d_input_e4m3range_fakequant'}
        for old,new in aliases.items():
            self.assertEqual(ExternalFaultConfig('external',old).mechanism,new)
            n,v=new.split('.',1);self.assertEqual(ExternalFaultConfig(int(n),v).mechanism,new)
            from demoncat.runtime.vllm_ascend.worker_extension.config import FaultConfig
            if n=='28':
                # Query proxy is an explicitly registered external site, not a
                # newly enabled ordinary catalog mechanism. Its real client uses
                # ExternalFaultConfig, as tested above.
                with self.assertRaises(ValueError):FaultConfig.from_dict(dict(fault_id=int(n),variant=v))
            else:self.assertEqual(FaultConfig.from_dict(dict(fault_id=int(n),variant=v)).mechanism,new)
        with self.assertRaises(ValueError):ExternalFaultConfig(3,'unreviewed')
