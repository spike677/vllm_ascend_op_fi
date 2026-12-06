import hashlib,unittest
from compare_installed_python import filtered_manifest_digest
class ManifestTests(unittest.TestCase):
    def test_only_known_extra_line_removed_without_reencoding(self):
        original=b'a'*64+b'  vllm/a.py\r\n'
        extra=b'b'*64+b'  vllm/_version.py\r\n'
        result=filtered_manifest_digest(extra+original,'vllm')
        self.assertEqual(result['remaining_lines'],1)
        self.assertEqual(result['sha256'],hashlib.sha256(original).hexdigest())
    def test_wrong_generated_count_and_duplicate_path_rejected(self):
        line=b'a'*64+b'  vllm/a.py\n'
        with self.assertRaisesRegex(ValueError,'GENERATED_FILE_SET'):filtered_manifest_digest(line,'vllm')
        with self.assertRaisesRegex(ValueError,'INVALID_INSTALL'):filtered_manifest_digest(line+line,'vllm')
