import hashlib,json,tempfile,unittest
from pathlib import Path
from collect_effect_run import selected_receipts


class Collection(unittest.TestCase):
    def test_selected_mechanism_keeps_all_three_complete_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);scopes=[]
            for i in range(3):
                name='EFFECT-RAW-a-'+str(i)+'.json';raw=json.dumps(dict(cycle=i)).encode()
                (root/name).write_bytes(raw)
                scopes.append(dict(effect_raw=dict(path='/evidence/'+name,sha256=hashlib.sha256(raw).hexdigest())))
            record=dict(schema='dcat.effect.raw.v1',scopes=scopes[:2],reopen_scope=scopes[2])
            p=root/'effect_a.json';p.write_text(json.dumps(record))
            (root/'unrelated.json').write_text('unrelated receipt is kept on host')
            files=selected_receipts(root,p.name)
            self.assertEqual(set(files),{'effect_a.json',*[f'EFFECT-RAW-a-{i}.json' for i in range(3)]})
            (root/'EFFECT-RAW-a-2.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):selected_receipts(root,p.name)
            record.pop('reopen_scope');p.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'THREE_COMPLETE'):selected_receipts(root,p.name)
            with self.assertRaisesRegex(ValueError,'FLAT_EFFECT'):selected_receipts(root,'../effect_a.json')
