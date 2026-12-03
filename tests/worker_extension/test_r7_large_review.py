import copy
import json
import tempfile
import unittest
from pathlib import Path

from dcatpfi_tools.records import digest, sha_file
from review_r7_large import check


class LargeReviewTests(unittest.TestCase):
    def fixture(self, root):
        names = ['18.api_half', 'external.row14_int8_token_post']; sha = 'a' * 64
        authority = dict(records=[dict(l3=dict(mechanism=n, registration_sha256=str(i + 1) * 64)) for i, n in enumerate(names)])
        audits = [dict(rank=r, mode='PRODUCT_REGISTERED', permit_present=False, registry_sha256=sha) for r in (0, 1)]
        report = dict(status='FORMAL_LARGE_COMPLETE', formal_before=audits,
                      formal_negatives=[dict(a, negatives=[dict(rejected=True, code='PRODUCT_COMBINATION_NOT_REGISTERED')] * 3) for a in audits],
                      formal_large=dict(status='FORMAL_LARGE_TWO_MECHANISMS_PASSED', results=[]))
        for i, name in enumerate(names):
            base = root / ('formal-large-' + name); base.mkdir()
            cap = dict(mode='PRODUCT_REGISTERED', product_qualified=True, mechanism=name,
                       admission_record_sha256=digest(dict(registry=sha, l3=str(i + 1) * 64)),
                       range=dict(max_context=8192, max_num_seqs=4, max_tokens=8190), warnings=['serial queue'])
            cmds = [('list fault', 0, None), ('show ' + name, 0, None),
                    ('inject external.unregistered_formal_probe', 4, None), ('inject ' + name, 0, None),
                    ('inject ' + name, 4, 'PRODUCT_SESSION_ALREADY_ACTIVE'), ('enable ' + name, 4, 'PRODUCT_SESSION_ALREADY_ACTIVE'),
                    ('query ' + name, 0, None), ('clean ' + name, 0, None),
                    ('clean ' + name, 4, 'PRODUCT_SESSION_NOT_ACTIVE'), ('disable ' + name, 4, 'PRODUCT_SESSION_NOT_ACTIVE')]
            commands = []
            for j, (command, rc, code) in enumerate(cmds):
                out, err = base / f'{j}-stdout.txt', base / f'{j}-stderr.txt'
                out.write_text(code or 'ok'); err.write_text('')
                commands.append(dict(command=command, exit_code=rc, expected_exit=rc, expected_code=code,
                                     stdout_sha256=sha_file(out), stderr_sha256=sha_file(err)))
            baseline = dict(choices=[dict(text='normal')])
            fault = dict(choices=[dict(text='changed', logprobs=dict(tokens=list(range(6))))])
            (base / 'responses.json').write_text(json.dumps(dict(responses=dict(baseline=baseline, off=baseline, health=baseline), fault=[fault, fault])))
            queue = dict(maximum=1, active=0, events=[dict(stage='entered', index=0, at=2, queued=1),
                dict(stage='completed', index=0, at=4), dict(stage='entered', index=1, at=5, queued=1.1),
                dict(stage='completed', index=1, at=6)])
            result = dict(status='PASSED', mode='PRODUCT_REGISTERED', mechanism=name, no_permit=audits,
                          audit=[dict(rank=r, leases=0, owners=0, bindings=0, wrappers=0) for r in (0, 1)],
                          capabilities=[copy.deepcopy(cap), copy.deepcopy(cap)], commands=commands, queue=queue)
            report['formal_large']['results'].append(result)
        return report, authority, sha

    def test_requires_original_responses_not_summary_boolean(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); report, authority, sha = self.fixture(root)
            self.assertEqual(check(report, root, authority, sha)['status'], 'R7_LARGE_CLI_ORIGINALS_VERIFIED')
            path = root / 'formal-large-18.api_half/responses.json'; response = json.loads(path.read_bytes())
            response['responses']['off']['choices'][0]['text'] = 'not restored'; path.write_text(json.dumps(response))
            with self.assertRaisesRegex(ValueError, 'R7_LARGE_RECOVERY_NOT_EXACT'):
                check(report, root, authority, sha)

    def test_missing_rank_wrong_sha_and_sequential_only_submission_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); report, authority, sha = self.fixture(root)
            for kind in ('rank', 'sha', 'queue'):
                modified = copy.deepcopy(report); result = modified['formal_large']['results'][0]
                if kind == 'rank': result['no_permit'] = result['no_permit'][:1]
                elif kind == 'sha': result['commands'][0]['stdout_sha256'] = '0' * 64
                else: result['queue']['events'][2]['queued'] = 4.5
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'R7_LARGE_'):
                    check(modified, root, authority, sha)


if __name__ == '__main__':
    unittest.main()
