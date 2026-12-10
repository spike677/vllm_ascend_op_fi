import json,unittest
from types import SimpleNamespace
from p3_docker_inventory import inspect_listed

class InventoryTests(unittest.TestCase):
    def test_removed_container_does_not_hide_remaining(self):
        def run(cmd,**kw):
            cid=cmd[-1]
            return SimpleNamespace(returncode=1 if cid=='abc' else 0,
                stdout='[]' if cid=='abc' else json.dumps([dict(Id=cid+'000',Name='/dcat-test')]),
                stderr='Error: No such object: abc\n' if cid=='abc' else '')
        rows,gone=inspect_listed(['abc','def'],run)
        self.assertEqual(gone,['abc']);self.assertEqual(rows[0]['Id'],'def000')
    def test_other_errors_still_fail(self):
        for err in ['permission denied','Cannot connect to Docker daemon','Error: No such object: other']:
            with self.assertRaisesRegex(RuntimeError,'DOCKER_INSPECT_FAILED'):
                inspect_listed(['abc'],lambda *a,**k:SimpleNamespace(returncode=1,stdout='',stderr=err))
    def test_wrong_success_identity_rejected(self):
        with self.assertRaisesRegex(ValueError,'IDENTITY'):
            inspect_listed(['abc'],lambda *a,**k:SimpleNamespace(returncode=0,stdout='[{"Id":"def"}]',stderr=''))
    def test_invalid_id_never_executes(self):
        with self.assertRaisesRegex(ValueError,'INVALID_CONTAINER_ID'):
            inspect_listed(['abc;bad'],lambda *a,**k:self.fail('MUST_NOT_EXECUTE'))

if __name__=='__main__':unittest.main()
