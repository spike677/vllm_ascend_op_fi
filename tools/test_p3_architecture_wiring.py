import unittest
from p3_architecture_wiring_m1 import selected_wiring

class WiringTests(unittest.TestCase):
    def test_same_layers_do_not_imply_same_attention_or_norm(self):
        cfg=dict(num_hidden_layers=2,layer_types=['linear_attention','full_attention'],model_type='qwen3_5_text',indexer_n_heads=4)
        dense=selected_wiring('qwen38',cfg);qsa=selected_wiring('qwen4',cfg)
        self.assertEqual(dense['attention'],'Qwen3NextAttention')
        self.assertEqual(qsa['attention'],'AscendQwen4ExpQSAAttention')
        self.assertNotEqual(dense['norms'],qsa['norms'])
        del cfg['indexer_n_heads']
        self.assertEqual(selected_wiring('qwen4',cfg)['attention'],'Qwen3NextAttention')
    def test_pcp_and_mtp_change_state_scope(self):
        cfg=dict(num_hidden_layers=1,layer_types=['full_attention'],indexer_n_heads=4)
        a=selected_wiring('qwen4',cfg);b=selected_wiring('qwen4',cfg,pcp=2,mtp=True)
        self.assertNotEqual(a['ple'],b['ple']);self.assertGreater(len(b['state_owners']),len(a['state_owners']))
    def test_unknown_layer_is_not_silently_ignored(self):
        with self.assertRaisesRegex(AssertionError,'UNREVIEWED_LAYER_TYPE'):
            selected_wiring('qwen4',dict(num_hidden_layers=1,layer_types=['new_attention']))
if __name__=='__main__':unittest.main()
