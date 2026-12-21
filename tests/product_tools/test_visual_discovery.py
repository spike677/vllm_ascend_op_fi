import copy
import json
import unittest
from unittest.mock import patch
import visual_cases as images
import visual_evidence as evidence
from build_discovery import fixtures

H='a'*64


def group(v=False):
    doc=dict(members=[0,1],bindings=False,plugin=False,calls_observed=False,
             qualification_granted=False,identity=[],status=[],sites=[])
    for n in (0,1):
        base=dict(rank=n,boot=str(n),ok=True)
        doc['identity'].append(dict(**base,tp=[0,1],ep=[0,1] if v else None,
              profile='v41-tp2-ep2' if v else 'q4-tp2',eager=True,async_scheduling=not v,
              prefix=not v,capacity=1 if v else 8,measure=False,plugin=False,software=dict(sha256=H)))
        doc['status'].append(dict(**base,binding=None,report=dict(idle=True,pins=0),trace=None))
        weight=dict(dtype='torch.bfloat16',projection='Linear' if v else 'AscendConv3dLayer',
                    shape=[1024,588] if v else [1152,3,2,16,16],weight=H,bias=H)
        rows={}
        for name,(mode,_) in evidence.CONTRACTS.items():
            rows[name]=dict(site='vision.patch_embed.proj' if v else 'visual.patch_embed.proj',
                witness=H,replica=weight,operands=weight,ownership=dict(layout='replicated_patch',
                rank=n,ordinal=n),method='V41Visual' if v else 'Q4Visual',role='image_patches',
                dispatch=dict(group=[0,1],images=1,model='v41' if v else 'q4',
                        operation='linear' if v else 'conv3d',reset='local_encoder_cache',
                        reader='vision.blocks.0.norm1' if v else 'visual.position_add',
                        sources=evidence.VSOURCE if v else evidence.SOURCE),
                reason='ValueError PATCH_CONV_REQUIRED' if v and mode.startswith(('patch_truncate','patch_asym'))
                       else 'ValueError SERVICE_READ_ONLY')
        doc['sites'].append(dict(**base,sites=rows))
    return doc


class VisualEvidence(unittest.TestCase):
    def test_source_observations_are_separate_from_current_and_legacy_dispatch(self):
        for v in (True, False):
            model = group(v)
            rows = [worker['sites']['b3.row20.image_previous'] for worker in model['sites']]
            key = next(iter(rows[0]['dispatch']['sources']))
            rows[1]['dispatch']['sources'] = dict(rows[1]['dispatch']['sources'], **{key: H})
            self.assertTrue(evidence.discovery_record(model,H,v)['b3.row20.image_previous']['matched'])
            for row in rows:
                row['upstream'] = dict(measured=row['dispatch'].pop('sources'))
                row['dispatch']['interface'] = 'patch.linear.norm1.1' if v else 'patch.conv3d.position_add.1'
            with self.assertRaisesRegex(ValueError, 'UPSTREAM'):
                evidence.discovery_record(model,H,v)
            rows[1]['upstream']['unverified'] = [key]
            for digest in (None, H):
                rows[1]['upstream']['measured'][key] = digest
                self.assertTrue(evidence.discovery_record(model,H,v)['b3.row20.image_previous']['matched'])
            rows[1]['dispatch']['interface'] = 'different'
            with self.assertRaisesRegex(ValueError, 'SITE'):
                evidence.discovery_record(model,H,v)

    def test_group(self):
        for v in (True,False):
            result=evidence.discovery_record(group(v),H,v)
            self.assertEqual(sum(r['matched'] for r in result.values()),2 if v else 4)
            x=group(v)
            x['status'][0]['boot']='replacement'
            with self.assertRaisesRegex(ValueError,'IDEN'):
                evidence.discovery_record(x,H,v)
            x=group(v)
            x['sites'][1]['sites']['b3.row20.image_previous']['permit']='unknown'
            with self.assertRaisesRegex(ValueError,'NO_TRIAL'):
                evidence.discovery_record(x,H,v)
            x=group(v)
            x['sites'][1]['sites']['b3.row20.image_previous']['dispatch']['reader']='unmatched'
            with self.assertRaisesRegex(ValueError,'SITE'):
                evidence.discovery_record(x,H,v)

    def test_encoder_diagnostic_does_not_count_as_trial(self):
        x=group(True)
        x['sites'][1]['sites']['b3.row32.visual_input_quant']={'reason':'PATCH_NO_LIVE_TOWER'}
        result=evidence.discovery_record(x,H,True)
        self.assertFalse(result['b3.row32.visual_input_quant']['matched'])
        for row in x['sites']:
            row['sites']['b3.row16.visual_compute_precision']['reason']='ValueError SERVICE_READ_ONLY'
        with self.assertRaisesRegex(ValueError,'LINEAR'):
            evidence.discovery_record(x,H,True)

    def test_protocol(self):
        src=fixtures()
        self.assertEqual(len(set(a['sha256'] for a in src)),7)
        self.assertEqual(src[0]['sha256'],'ff724b9768113616b5f6265d58b92706c19ab397dcd6128f08b682074e3c66b8')
        with patch.object(images.Path,'read_bytes',return_value=json.dumps(src).encode()):
            self.assertEqual(images.images(),src)
        bad=copy.deepcopy(src)
        bad[0]['base64']=bad[1]['base64']
        with patch.object(images.Path,'read_bytes',return_value=json.dumps(bad).encode()):
            with self.assertRaisesRegex(ValueError,'IDENTITY'):
                images.images()
        for tok in ([1,2,3,4],[1,2,3,False],None):
            raw=dict(choices=[dict(index=0,token_ids=tok,message=dict(content=''))])
            if tok==[1,2,3,4]:
                self.assertEqual(images.choice(raw,4)[0],tok)
            else:
                with self.assertRaisesRegex(ValueError,'CHOICE'):
                    images.choice(raw,4)
