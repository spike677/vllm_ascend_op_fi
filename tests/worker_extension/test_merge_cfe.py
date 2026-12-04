import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from tools.merge_cfe import merge, main


class MergeCfe(unittest.TestCase):
    def test_existing_duplicates_warn_and_preserve_every_byte(self):
        old = b'[ai_model_inj]\r\nmechanism=old.a\r\n[ai_model_inj]\r\nmechanism=old.a'
        result, report = merge(old, b'[new]\nmechanism=new.one\n')
        self.assertEqual(result[:len(old)], old)
        self.assertEqual([x['code'] for x in report['warnings']],
                         ['CFE_EXISTING_DUPLICATE_SECTION', 'CFE_EXISTING_DUPLICATE_MECHANISM'])
        for new in (b'[ai_model_inj]\nmechanism=new.one', b'[new]\nmechanism=old.a',
                    b'[new]\nmechanism=new.one\n[other]\nmechanism=new.one'):
            with self.subTest(new=new), self.assertRaises(ValueError):
                merge(old, new)

    def test_preserves_original_bytes_including_bom_crlf_and_missing_final_newline(self):
        old = b'\xef\xbb\xbf# old\r\n[ old ]\r\nmechanism = old.one'
        new = b'\xef\xbb\xbf[ new ]\nmechanism = new.one\n'
        merged, proof = merge(old, new)
        self.assertEqual(merged[:len(old)], old)
        self.assertEqual(merged[len(old):], b'\n[ new ]\nmechanism = new.one\n')
        self.assertTrue(proof['original_bytes_preserved'])

    def test_rejects_section_and_mechanism_conflicts_without_renaming(self):
        old = b'[ old ]\nmechanism = old.one\n'
        for new in (b'[old]\nmechanism = new.one', b'[new]\nmechanism = old.one',
                    b'[new]\nmechanism=x.one\n[new]\nmechanism=y.one'):
            with self.subTest(new=new), self.assertRaises(ValueError):
                merge(old, new)

    def test_check_is_readonly_and_output_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d); old = root/'old'; new = root/'new'; output = root/'merged'
            old.write_bytes(b'[old]\nmechanism=old.one'); new.write_bytes(b'[new]\nmechanism=new.one')
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            args = ['--existing', str(old), '--addition', str(new)]
            self.assertEqual(main(args+['--check']), 0)
            self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})
            self.assertEqual(main(args+['--output', str(output)]), 0)
            first = output.read_bytes()
            self.assertEqual(main(args+['--output', str(output)]), 4)
            self.assertEqual(first, output.read_bytes())
