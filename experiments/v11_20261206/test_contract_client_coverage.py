import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch
from contract_survey_client import collect, fingerprint


class CoverageClientTests(unittest.TestCase):
    def test_real_capture_summary_is_observation_not_binding_and_retains_raw_metadata(self):
        report=dict(status='READONLY_COMPLETE',members=[0,1],bound_contracts=0,name_states={'unknown':65},
            ranks=[dict(rank=r,model_capabilities={'actual_forward_observed':False}) for r in (0,1)])
        def call(base,path,payload=None,timeout=180):
            if path=='/v11/contracts':return report
            if path=='/v1/completions':return dict(choices=[dict(index=0,text='answer')])
            if path.endswith('/start'):return dict(status='STARTED')
            if path.endswith('/stop'):return dict(ranks=[dict(rank=r,complete=True,total_events=3) for r in (0,1)])
            if path.endswith('/page'):
                ranks=[]
                for r in (0,1):
                    row=dict(rank=r,events=[dict(kind='frame_begin',frame=1),dict(kind='module_output',site='real.module'),
                                           dict(kind='operator',schema='real::op(Tensor x) -> Tensor')])
                    row['sha256']=fingerprint(row);ranks.append(row)
                return dict(ranks=ranks)
            raise AssertionError(path)
        with tempfile.TemporaryDirectory() as tmp,patch('contract_survey_client.call',side_effect=call):
            root=pathlib.Path(tmp);request=root/'request.json';request.write_text(json.dumps({'max_tokens':4}))
            state=collect('http://127.0.0.1:19374',root/'out',[0,1],request)
            self.assertEqual(state['status'],'READONLY_COMPLETE')
            self.assertNotIn('bound_contracts',state)
            self.assertTrue(state['observation_coverage']['actual_forward_observed'])
            self.assertEqual(state['observation_coverage']['per_rank']['1'],dict(module_sites=1,operator_schemas=1,execution_frames=1))
            self.assertFalse(state['injection_allowed'])
            self.assertEqual(json.loads((root/'out/survey.json').read_text())['bound_contracts'],0)


if __name__=='__main__':unittest.main()
