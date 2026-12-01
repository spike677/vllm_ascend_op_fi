import copy,unittest
from projection_evidence import check_site,bf16_sha


def site():
    return dict(rewritten_region=dict(object_id=1,storage_id=2,storage_address=1024,storage_bytes=128,
        byte_start=16,byte_end=18,shape=[1],stride=[1],dtype='torch.bfloat16',device='npu:0',
        lease_token=1,generation=1,owner='owner'),
        shape=[3,4],stride=[4,1],dtype='torch.bfloat16',consumed=True,restored=True,
        before_sha256=bf16_sha(20.),restored_sha256=bf16_sha(20.),after_sha256=bf16_sha(12.),
        changed_elements=1,full_range_control_passed=True,
        paired_operator_output=dict(producer='torch_npu.npu_quant_matmul',scope='SELECTED_CELL_OF_SAME_REAL_RETURN',
        source='ACTUAL_CAPTURED_QMM_OPERANDS_AND_ACTUAL_RETURN',index=[2,0],native_value=20.,replacement_value=12.,
        full_range_reference=20.,control_tolerance=.1))


class ProjectionEvidence(unittest.TestCase):
    def test_real_bytes_and_pair(self):check_site(site(),'39.matmul_range','npu:0')
    def test_old_summary_cannot_be_promoted(self):
        s=site();s.pop('rewritten_region')
        with self.assertRaisesRegex(ValueError,'ACTUAL_REGION'):check_site(s,'39.matmul_range','npu:0')
    def test_other_return_or_wrong_value_rejected(self):
        for key,value in [('index',[0,0]),('replacement_value',14.),('scope','SEPARATE_BASELINE_RUN')]:
            s=site();s['paired_operator_output'][key]=value
            with self.assertRaises(ValueError):check_site(s,'39.matmul_range','npu:0')
    def test_byte_bounds_device_and_changed_evidence(self):
        for change in ({'byte_end':129},{'device':'npu:1'},{'owner':''}):
            s=site();s['rewritten_region'].update(change)
            with self.assertRaises(ValueError):check_site(s,'39.matmul_range','npu:0')
        s=site();s['changed_elements']=0
        with self.assertRaisesRegex(ValueError,'CHANGE_CONTRADICTION'):check_site(s,'39.matmul_range','npu:0')
    def test_nonrepresentable_value_cannot_match_bf16(self):
        with self.assertRaisesRegex(ValueError,'BF16_REPRESENTABLE'):bf16_sha(1.001)
