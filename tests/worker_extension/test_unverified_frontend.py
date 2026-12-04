import contextlib
import copy
import io
import json
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dcatpfi_tools import registry,sessions
from dcatpfi_tools.records import Refusal
from demoncat.runtime.vllm_ascend.worker_extension.environment_admission import all_rank_environment,status_fields


class UnverifiedFrontend(unittest.TestCase):
    def setUp(self):
        self.environment=dict(environment_status='UNVERIFIED_ENVIRONMENT',environment_message='未验证环境',
            environment_differences={'hardware_device_name':dict(expected='Ascend910B4',actual='Ascend910B3')},
            qualification_granted=False,technical=dict(applicable=True,reasons=[]),
            registry_sha256='a'*64,reference_l3_sha256='b'*64)
        self.info=dict(mode='PRODUCT_REGISTERED',deployment_sha256='c'*64,socket_path='/fixture',
            candidates=[dict(mechanism='18.api_half',product_qualified=False,
                mode='PRODUCT_REGISTERED',admission_record_sha256='d'*64,
                environment_status='UNVERIFIED_ENVIRONMENT',environment_admission=self.environment)])

    def test_live_projection_is_not_a_formal_l3_and_unrelated_records_not_borrowed(self):
        rows=sessions.match_records([],self.info)
        self.assertEqual(len(rows),1);row=rows[0]
        self.assertTrue(row['live_projection_only']);self.assertFalse(row['qualification_granted'])
        self.assertNotIn('registration_sha256',row);self.assertNotIn('admission',row)
        self.assertEqual(row['implementation_status'],'UNVERIFIED_ENVIRONMENT')

    def test_unverified_session_uses_live_deployment_without_formal_record_fields(self):
        observed=SimpleNamespace(st_uid=1000,st_gid=1000,st_ino=123)
        with tempfile.TemporaryDirectory() as temp,patch.object(sessions,'handshake',return_value=(observed,self.info)):
            path=Path(temp)/'session.json'
            row=sessions.write_session('/fixture','unverified','cli',[],output=path)
            self.assertEqual(row['deployment_id'],self.info['deployment_sha256'])
            self.assertEqual(json.loads(path.read_text())['deployment_identity'],self.info['deployment_sha256'])
            self.assertNotIn('qualification_granted',row)

    def test_all_frontend_verbs_show_unverified_difference_and_allow_technical_pass(self):
        def invoke(*args):return dict(mechanism='18.api_half',result=dict(environment_admission=self.environment,product_qualified=False))
        for command in (['list'],['show','18.api_half'],['enable','18.api_half'],['status','18.api_half'],['disable','18.api_half']):
            with self.subTest(command=command),patch.object(sessions,'select',return_value=self.info),patch.object(sessions,'invoke',side_effect=invoke):
                stream=io.StringIO()
                with contextlib.redirect_stdout(stream):code=registry.main(command+['--socket','/fixture'])
                self.assertEqual(code,0,stream.getvalue())
                self.assertIn('未验证环境',stream.getvalue())
                from dcatpfi_tools.presentation import read_saved_output
                self.assertIn('Ascend910B3',json.dumps(read_saved_output(stream.getvalue())))

    def test_mechanism_unavailable_refuses_enable_only_and_bad_proof_is_not_trusted(self):
        self.environment['technical']=dict(applicable=False,reasons=['TARGET_SOURCE_SHA256_MISMATCH'])
        with patch.object(sessions,'select',return_value=self.info),patch.object(sessions,'invoke') as invoke,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(registry.main(['enable','18.api_half','--socket','/fixture']),4)
            self.assertEqual(registry.main(['show','18.api_half','--socket','/fixture']),0)
            invoke.assert_not_called()
        self.environment['qualification_granted']=True
        with self.assertRaisesRegex(Refusal,'PROOF_INVALID'):sessions.match_records([],self.info)

    def test_all_rank_report_must_match_and_status_cannot_claim_qualification(self):
        rows=[dict(environment_admission=copy.deepcopy(self.environment)) for _ in range(2)]
        result=all_rank_environment(rows)
        client=SimpleNamespace(_environment_admission=result,registration='d'*64)
        self.assertFalse(status_fields(client)['product_qualified'])
        rows[1]['environment_admission']['chip_model']='different'
        with self.assertRaisesRegex(ValueError,'RANK_MISMATCH'):all_rank_environment(rows)
