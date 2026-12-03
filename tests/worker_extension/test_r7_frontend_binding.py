import unittest

from dcatpfi_tools.records import digest
from r7_frontend_binding import observed_token


class FrontendBindingTests(unittest.TestCase):
    def fixture(self):
        record = dict(mechanism='18.api_half', expected_ranks=[0, 1],
                      implementation_sha256='1' * 64, deployment_sha256='2' * 64)
        authority = dict(records=[dict(l3=dict(mechanism='18.api_half', registration_sha256='3' * 64))])
        sha = '4' * 64
        token = digest(dict(registry=sha, l3='3' * 64))
        caps = [dict(rank=rank, mechanism='18.api_half', mode='PRODUCT_REGISTERED',
                     product_qualified=True, registration_sha256='2' * 64,
                     admission_record_sha256=token, range=dict(max_context=1024, max_tokens=1022))
                for rank in (0, 1)]
        scalar = dict(mechanism='18.api_half', implementation_sha256='1' * 64, product_capabilities=caps)
        return record, scalar, authority, sha

    def test_binds_observed_token_and_preserves_service_range(self):
        args = self.fixture()
        token, service = observed_token(*args)
        self.assertEqual(token, args[1]['product_capabilities'][0]['admission_record_sha256'])
        self.assertEqual(service['max_tokens'], 1022)
        service['max_tokens'] = 4
        self.assertEqual(args[1]['product_capabilities'][0]['range']['max_tokens'], 1022)

    def test_missing_rank_mixed_mode_and_changed_authority_fail(self):
        for field, value in [('rank', 0), ('mode', 'PRODUCT_ACCEPTANCE_ONLY'),
                             ('product_qualified', False), ('admission_record_sha256', '5' * 64),
                             ('registration_sha256', '6' * 64), ('mechanism', '22.wrong_row'),
                             ('range', dict(max_context=8192))]:
            with self.subTest(field=field):
                args = self.fixture()
                args[1]['product_capabilities'][1][field] = value
                with self.assertRaisesRegex(ValueError, 'R7_'):
                    observed_token(*args)
        args = list(self.fixture()); args[3] = '7' * 64
        with self.assertRaisesRegex(ValueError, 'R7_OBSERVED_FORMAL_CAPABILITY_MISMATCH'):
            observed_token(*args)

    def test_scalar_identity_cannot_be_borrowed(self):
        for field, value in [('mechanism', '22.wrong_row'), ('implementation_sha256', '8' * 64)]:
            args = self.fixture(); args[1][field] = value
            with self.assertRaisesRegex(ValueError, 'R7_OBSERVED_FORMAL_CAPABILITY_MISMATCH'):
                observed_token(*args)

    def test_persistent_rankless_shape_requires_worker_identity_join(self):
        args = self.fixture(); record, scalar, authority, _ = args
        name = 'external.row2_faulty_requant'
        record['mechanism'] = scalar['mechanism'] = authority['records'][0]['l3']['mechanism'] = name
        for cap in scalar['product_capabilities']:
            del cap['rank']; cap['mechanism'] = name
            cap['external_provider'] = dict(region_kind='persistent_weight')
        scalar['worker_identity'] = [dict(rank=r, worker_start_identity='w'+str(r), process_start_identity='p'+str(r)) for r in (0, 1)]
        scalar['workers'] = [dict(rank=r) for r in (0, 1)]
        observed_token(*args)
        scalar['worker_identity'][1]['worker_start_identity'] = 'w0'
        with self.assertRaisesRegex(ValueError, 'R7_OBSERVED_FORMAL_CAPABILITY_MISMATCH'):
            observed_token(*args)


if __name__ == '__main__':
    unittest.main()
