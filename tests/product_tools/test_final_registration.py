"""Synthetic CPU fixtures, not product qualification."""
import unittest

import test_contract as fixture
import test_final_release_bundle as chain_fixture
from final_release_bundle import build as join
from final_registration import build
from dcatpfi_tools.records import load, sha_file, verify_l3, verify_evidence


class Registration(unittest.TestCase):
    setUp = fixture.Registration.setUp
    save = chain_fixture.FinalBundle.save
    prepare = chain_fixture.FinalBundle.prepare

    def final(self):
        args = self.prepare()
        join(**args)
        return args['output']

    def test_complete_chain_registers_without_changing_originals(self):
        source = self.final()
        before = {p: sha_file(p) for p in source.rglob('*') if p.is_file()}
        output = self.root / 'registration'
        result = build([source], 'f'*64, fixture.META, output)
        self.assertEqual(result['registered'], 1)
        records = load(output / 'l3.json')['records']
        verify_l3(records)
        self.assertTrue(records[0]['qualification_granted'])
        self.assertEqual(records[0]['implementation_status'], 'FORMAL_PASS')
        verify_evidence(records[0], output)
        self.assertIn('acceptance_only = false', (output / 'registered.cfe').read_text())
        for p, sha in before.items():
            self.assertEqual(sha_file(p), sha)

    def test_acceptance_only_cannot_be_registered(self):
        args = self.prepare()
        self.save(args['acceptance'] / 'final-record.json',
                  load(args['acceptance'] / 'acceptance-record.json'))
        with self.assertRaisesRegex(ValueError, 'RF_RELEASE_CHAIN_REQUIRED'):
            build([args['acceptance']], 'f'*64, fixture.META, self.root / 'registration')

    def test_wrong_release_and_duplicate_refused(self):
        source = self.final()
        for bundles, sha, error in (([source], 'a'*64, 'IMPLEMENTATION_MISMATCH'),
                                    ([source, source], 'f'*64, 'DUPLICATE')):
            with self.assertRaisesRegex(ValueError, error):
                build(bundles, sha, fixture.META, self.root / 'registration')

    def test_corrupt_chain_refused_before_output(self):
        source = self.final()
        record = load(source / 'final-record.json')
        (source / record['release_chain']['path']).write_text('{}')
        with self.assertRaises(ValueError):
            build([source], 'f'*64, fixture.META, self.root / 'registration')
        self.assertFalse((self.root / 'registration').exists())
