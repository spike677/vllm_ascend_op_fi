import base64,hashlib,unittest
from rc1_nan_words import compare


def raw(words):
    data=b''.join(x.to_bytes(2,'little') for x in words)
    return dict(dtype='torch.bfloat16',shape=[len(words)],logical_bytes=len(data),logical_sha256=hashlib.sha256(data).hexdigest(),raw_base64=base64.b64encode(data).decode())


class NanWordsTests(unittest.TestCase):
    def test_nan_payload_is_diagnostic_not_byte_success(self):
        r=compare(dict(stage='ACTUAL_WRITE',expected_write=raw([0x7f81]),actual_write=raw([0x7fc0])))
        self.assertTrue(r['all_captured_differences_are_nan_payloads']);self.assertFalse(r['strict_bytes_equal'])
        self.assertEqual(r['canonicalization_root_cause'],'UNPROVEN_REPLAY_REQUIRED')

    def test_inf_and_signed_zero_are_not_nan_payloads(self):
        for a,b in [(0x7f80,0x7fc0),(0,0x8000)]:
            r=compare(dict(stage='REFERENCE',expected_write=raw([a]),actual_write=raw([b])))
            self.assertFalse(r['all_captured_differences_are_nan_payloads']);self.assertFalse(r['strict_bytes_equal'])

    def test_changed_raw_words_refused(self):
        a=raw([0x7f81]);a['raw_base64']=raw([0x7fc0])['raw_base64']
        with self.assertRaisesRegex(ValueError,'BYTES_CHANGED'):compare(dict(stage='ACTUAL_WRITE',expected_write=a,actual_write=raw([0x7fc0])))
