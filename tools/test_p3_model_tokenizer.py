import json,tempfile,unittest,hashlib
from pathlib import Path
from p3_model_tokenizer import prepare,sha

class Tokenizer:
    def __init__(self,tokens):self.tokens=tokens;self.length_calls=0
    def encode(self,text,add_special_tokens):assert text=='same source text' and add_special_tokens;return self.tokens
    def __len__(self):self.length_calls+=1;return 128

class Tests(unittest.TestCase):
    def test_vocabulary_size_read_once_not_once_per_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,root=self.fixture(tmp);tokenizer=Tokenizer([7]*4200)
            prepare(model,root,lambda *a,**k:tokenizer)
            self.assertEqual(tokenizer.length_calls,1)
    def fixture(self,tmp):
        root=Path(tmp)/'evidence';root.mkdir();model=Path(tmp)/'model';model.mkdir()
        (model/'config.json').write_text('{}');(model/'tokenizer.json').write_text('{}')
        (root/'model-selection.json').write_text(json.dumps(dict(model='glm',config_sha256=sha(model/'config.json'))))
        (root/'rope8k-tokenize-request.json').write_text(json.dumps(dict(prompt='same source text',add_special_tokens=True)))
        config=dict(schema='dcat.inject-validation.v1',recipes={'r':'8k'},profiles={'8k':dict(endpoint='completion',timeout_seconds=120,request=dict(model='acceptance',prompt=[248045]*4100,max_tokens=4,temperature=0,seed=42))})
        (root/'validation.json').write_text(json.dumps(config));return model,root
    def test_actual_tokenizer_replaces_foreign_ids_before_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model,root=self.fixture(tmp);before={p.name:sha(p) for p in model.iterdir()};calls=[]
            def factory(path,**kwargs):calls.append((path,kwargs));return Tokenizer([7]*4200)
            prepare(model,root,factory)
            proof=json.loads((root/'model-tokenizer-proof.json').read_text())
            self.assertEqual(proof['count'],4200);self.assertEqual(proof['validation_sha256'],sha(root/'validation.json'))
            self.assertEqual(before,{p.name:sha(p) for p in model.iterdir()})
            self.assertEqual(calls[0][1],dict(trust_remote_code=True,local_files_only=True))
            from dcatpfi_tools.b3_validation_requests import ValidationRequests
            plan=ValidationRequests(root/'validation.json',proof['validation_sha256'],None).plan('r')
            self.assertEqual(plan['request']['prompt'],[7]*4200)
    def test_invalid_ids_short_context_and_changed_model_refuse_before_rewrite(self):
        for case in ('ids','short','long','config'):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as tmp:
                model,root=self.fixture(tmp);before=(root/'validation.json').read_bytes()
                tokens={'ids':[130]*4200,'short':[7]*4096,'long':[7]*8185,'config':[7]*4200}[case]
                if case=='config':(model/'config.json').write_text('{"changed":true}')
                with self.assertRaises(AssertionError):prepare(model,root,lambda *a,**k:Tokenizer(tokens))
                self.assertEqual(before,(root/'validation.json').read_bytes())
                self.assertFalse((root/'model-tokenizer-proof.json').exists())
if __name__=='__main__':unittest.main()
