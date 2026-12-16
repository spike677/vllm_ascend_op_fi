"""SWR download identity is independent of the signed historical source."""
import json
from pathlib import Path
import unittest
import v41_image_restore45 as s

FOLDER=Path('.codex-tmp/framework-image-metadata/v0.32.0rc1-a3-20261212')


class SwrIdentity(unittest.TestCase):
    def test_installed_must_match_current_and_all_ordered_layers(self):
        ids=['sha256:'+('%064x'%i) for i in range(18)]
        image=dict(Id=s.CONFIG,Architecture='arm64',Os='linux',RepoDigests=[s.SWR],
                   RootFS=dict(Layers=ids),Size=25655239450)
        proof=dict(diff_ids=list(ids),source=s.SWR)
        self.assertEqual(s.imported(image,proof)['Id'],s.CONFIG)
        for diff in (dict(Id=s.DIGEST),dict(RepoDigests=[s.HISTORICAL_REF]),dict(RepoDigests=[]),
                     dict(Architecture='amd64'),dict(Os='windows'),dict(Size=0),
                     dict(RootFS=dict(Layers=ids[::-1])),dict(RootFS=dict(Layers=ids[:-1]))):
            self.assertRaisesRegex(ValueError,'IMAGE_DRIFT',s.imported,dict(image,**diff),proof)

    @unittest.skipUnless((FOLDER/'config.json').is_file(),'original image metadata required')
    def test_immutable_inputs(self):
        data=[(FOLDER/(name+'.json')).read_bytes() for name in ('index','manifest','config')]
        meta=dict(rootfs_diff_ids=json.loads(data[2])['rootfs']['diff_ids'])
        self.assertEqual(s.verify_swr(data,meta)['source'],s.SWR)
        for i in range(3):
            copy=list(data)
            copy[i]+=b' '
            self.assertRaisesRegex(ValueError,'SWR_DIGEST',s.verify_swr,copy,meta)
        self.assertRaisesRegex(ValueError,'SWR_ROOTFS',s.verify_swr,data,dict(rootfs_diff_ids=[]))
        state=dict(status='PULLED_VERIFIED',expected_id=s.CONFIG,image=s.HISTORICAL_REF,
                   actual_unpacked_size=25655239450)
        image=dict(RepoDigests=[s.HISTORICAL_REF],Architecture='arm64',Size=25655239450,Id=s.CONFIG)
        meta.update(image='quay.io/ascend/vllm-ascend:v0.32.0rc1-a3',arm64_manifest_digest=s.DIGEST,
                    config_id=s.CONFIG,compressed_layer_bytes=9530471410,layer_count=18)
        self.assertEqual(s.verified_budget(meta,state,image,data[1])+15*s.GIB,67236119493)
        state['image']=s.SWR
        self.assertRaisesRegex(ValueError,'IDENTITY',s.verified_budget,meta,state,image,data[1])
