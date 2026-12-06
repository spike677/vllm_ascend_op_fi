import json,types,unittest
from unittest.mock import Mock
from card_isolation import inspect_one


def reply(code=0,out='',err=''):return types.SimpleNamespace(returncode=code,stdout=out,stderr=err)


class Tests(unittest.TestCase):
    def test_disappeared_container_is_skipped_after_recheck(self):
        run=Mock(side_effect=[reply(1,err='Error: No such object: abc'),reply(out='def\n')])
        self.assertIsNone(inspect_one('abc',run));self.assertEqual(run.call_count,2)

    def test_unexpected_inspection_failure_is_not_ignored(self):
        run=Mock(return_value=reply(1,err='Cannot connect to Docker daemon'))
        with self.assertRaisesRegex(RuntimeError,'DOCKER_INSPECTION_FAILED'):inspect_one('abc',run)

    def test_missing_but_still_listed_is_not_ignored(self):
        run=Mock(side_effect=[reply(1,err='No such object: abc'),reply(out='abcdef\n')])
        with self.assertRaisesRegex(RuntimeError,'UNCONFIRMED'):inspect_one('abc',run)

    def test_verified_identity_and_stopped_state(self):
        row=dict(Id='abcdef',State=dict(Running=False))
        self.assertEqual(inspect_one('abc',Mock(return_value=reply(out=json.dumps([row])))),row)
        with self.assertRaisesRegex(RuntimeError,'IDENTITY'):
            inspect_one('xyz',Mock(return_value=reply(out=json.dumps([row]))))


if __name__=='__main__':unittest.main()
