import json,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/overnight_20261203'))
from night_state import sync,sync_error


class NightStateTests(unittest.TestCase):
    def test_timeout_preserves_review_and_success_replays_window_events(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'state.json';mirror=Path(folder)/'mirror.json'
            state=dict(tasks={'range_smoke':{'completed_observations':0},
                              'v2_development':{'review_status':'DEVELOPMENT_REVIEWED'}},
                       active_window='/previous',stage_events=[],review={'passed':3})
            path.write_text(json.dumps(state))
            sync_error(path,mirror,subprocess.TimeoutExpired('ssh',45))
            failed=json.loads(path.read_bytes())
            self.assertEqual(failed['active_window'],'/previous')
            self.assertTrue(failed['active_window_observation_stale'])
            self.assertEqual(failed['review'],state['review'])
            remote=dict(owner_stop=False,windows=[dict(root='/new',kind='v2-development',
                status='COLLECTED_PENDING_REVIEW',started_at='start',ended_at='end')])
            response=type('Reply',(),dict(returncode=0,stdout=json.dumps(remote)))()
            with patch('night_state.subprocess.run',return_value=response):sync(path,mirror)
            result=json.loads(path.read_bytes())
            self.assertEqual(result['sync_health']['status'],'OK')
            self.assertFalse(result['active_window_observation_stale'])
            self.assertIsNone(result['active_window'])
            self.assertEqual(result['tasks']['v2_development']['review_status'],'DEVELOPMENT_REVIEWED')
            self.assertEqual([e['event'] for e in result['stage_events']],['STATE_SYNC_ERROR','OPEN','CLOSE'])
            self.assertEqual(path.read_bytes(),mirror.read_bytes())


if __name__=='__main__':unittest.main()
