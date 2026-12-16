"""No-network checks for exact public ARM layer resumption."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

import v41_parts54 as p


class VerifiedRanges(unittest.TestCase):
    def test_only_matching_range_and_size(self):
        def reply(code,content,body):
            return NS(status=code,headers={'Content-Range':content},read=BytesIO(body).read)
        self.assertEqual(p.receive(reply(206,'bytes 2-4/5',b'cat'),2,5,5),b'cat')
        self.assertEqual(p.receive(reply(200,None,b'cat'),0,3,3),b'cat')
        for r in (reply(200,None,b'cat'),reply(206,'bytes 0-2/5',b'cat'),
                  reply(206,'bytes 2-4/5',b'ca'),reply(206,'bytes 2-4/5',b'cats')):
            with self.assertRaises(ValueError):
                p.receive(r,2,5,5)

    def test_interruption_rechecks_and_never_downloads_verified_bytes(self):
        data=b'12345'
        layers=[dict(digest=p.sha(data),size=5)]
        with TemporaryDirectory() as temp, patch.object(p,'STEP',2), patch.object(
                p.shutil,'disk_usage',return_value=NS(free=2**40)):
            folder=Path(temp)
            requests=[]
            def receive(layer,start,end,deadline):
                requests.append(start)
                if start==0:
                    (folder/'pause').touch()
                return data[start:end]
            with patch.object(p,'fetch',receive):
                p.acquire(folder,layers,60,folder/'pause')
                self.assertEqual(requests,[0])
                (folder/'pause').unlink()
                p.acquire(folder,layers,60,folder/'pause')
                self.assertEqual(requests,[0,2,4])
                state=json.loads((folder/'ranges.json').read_bytes())
                self.assertEqual((state['phase'],state['verified_layers']),('verified',[p.sha(data)]))
                (folder/next(iter(state['parts']))).write_bytes(b'xx')
                with self.assertRaisesRegex(ValueError,'RECHECK_PART'):
                    p.acquire(folder,layers,60,folder/'pause')
                self.assertEqual(requests,[0,2,4])

    def test_layer_hash_and_disk_floor(self):
        with TemporaryDirectory() as temp, patch.object(p,'fetch',return_value=b'b') as request:
            folder=Path(temp)
            args=(folder,[dict(digest=p.sha(b'a'),size=1)],10,folder/'stop')
            with patch.object(p.shutil,'disk_usage',return_value=NS(free=1)):
                with self.assertRaisesRegex(ValueError,'SPACE'):
                    p.acquire(*args)
                request.assert_not_called()
            with patch.object(p.shutil,'disk_usage',return_value=NS(free=2**40)):
                with self.assertRaisesRegex(ValueError,'COMPRESSED_LAYER'):
                    p.acquire(*args)

    def test_no_second_downloader_for_a_live_original(self):
        with TemporaryDirectory() as temp, patch.object(p,'STORE',Path(temp)), patch.object(
                p,'catalogue',return_value=[]),patch.object(p,'acquire') as acquire:
            for state in [dict(status='PULLING'),dict(status='FAILED',pull_exited=False),
                          dict(status='FAILED',pull_exited=True,present=True)]:
                (p.STORE/'server-result.json').write_text(json.dumps(state))
                with self.assertRaisesRegex(ValueError,'ORIGINAL_STILL_ACTIVE'):
                    p.run()
            acquire.assert_not_called()
