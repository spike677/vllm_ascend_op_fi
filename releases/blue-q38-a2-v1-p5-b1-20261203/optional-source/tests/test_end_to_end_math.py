import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch
from dcatpfi_effect.host import MeasurementSession
from dcatpfi_effect.observer import SafeObserver
from dcatpfi_effect.comparison import exact_validation
from tools.effect_raw_observer import ModelEffectObserver as LegacyObserver
from tools.effect_offline_summary import summarize as legacy_summary


class EndToEndMath(unittest.TestCase):
    def measure(self, legacy=False, suite='validation4'):
        observers={};runners={}
        client=NS(identity=NS(owner='fixture-owner'),bound=False)
        client.capabilities=lambda:[dict(mechanism='18.api_half',mode='PRODUCT_REGISTERED',
            product_qualified=True,registration_sha256='a'*64) for _ in (0,1)]
        def enable():client.bound=True;return {'enabled':True}
        def disable():client.bound=False;return {'recovered':True}
        client.status=lambda:dict(enabled=client.bound)
        def forbidden(*a,**kw):raise AssertionError('Measurement must not control fault')
        client.enable=client.disable=client.detach=forbidden
        def rpc(**kw):
            rows=[]
            for rank in (0,1):
                action=kw['action'];options=kw['options']
                if action=='install':
                    runner=NS(input_batch=NS(req_ids=[]),requests={});runners[rank]=runner
                    cls=LegacyObserver if legacy else SafeObserver
                    observers[rank]=cls(runner,owner='fixture-owner',rank=rank)
                    result=dict(status='INSTALLED')
                elif action=='begin':observers[rank].begin(**options);result=dict(status='STARTED')
                elif action=='end':
                    result=observers[rank].end()
                    if legacy:result=dict(status='MEASUREMENT_PHASE_COMPLETE',phase=result)
                elif action=='suspend':
                    observers[rank].phase=None;observers[rank].pending=None;result=dict(status='SUSPENDED')
                else:
                    result=observers[rank].close()
                    if legacy:result['cleanup_complete']=True
                rows.append(dict(ok=True,result=dict(result,rank=rank,owner='fixture-owner')))
            return rows
        def send(client,question,sampling):
            prompt=[ord(c) for c in question['id']];answers=[]
            for rank in (0,1):
                runner=runners[rank];observer=observers[rank];rid='current'
                runner.input_batch.req_ids=[rid]
                req=NS(prompt_token_ids=prompt,output_token_ids=[],mm_features=[],sampling_params=NS(logprobs=sampling['logprobs']))
                runner.requests={rid:req}
                for pos in range(4):
                    logits=torch.tensor([[1.,2.,3.,4.,5.]],dtype=torch.float32)
                    if client.bound:logits[0,1]+=5.
                    observer.hidden(None,(),logits);observer.logits(None,(),logits)
                    output=NS(sampled_token_ids=logits.argmax(-1).reshape(-1,1))
                    replacement=observer.sample(None,(),output)
                    req.output_token_ids.append(int((replacement or output).sampled_token_ids[0,0]))
                answers.append(list(req.output_token_ids))
            self.assertEqual(answers[0],answers[1])
            return dict(text=' '.join(map(str,answers[0])),prompt_token_ids=prompt,finish_reason='length')
        session=MeasurementSession(clients={'18.api_half':client},rpc=rpc,send=send,exclusive=contextlib.nullcontext,
            authorize_operator=lambda *a:True,implementation_sha256='b'*64,operator='trusted')
        session.command('baseline','18.api_half',principal='trusted',suite=suite)
        enable()
        session.command('measure','18.api_half',principal='trusted',suite=suite)
        disable()
        return session.command('report','18.api_half',principal='trusted',suite=suite)

    def test_original_algorithm_matches_every_position_and_summary_exactly(self):
        legacy=self.measure(legacy=True);current=self.measure()
        proof=exact_validation(current['record'],legacy['record'])
        self.assertEqual(proof['status'],'EXACT_MATCH',proof)
        self.assertEqual(current['summary'],legacy_summary(current['record']))
        self.assertEqual(current['summary']['forced_decode_positions'],24)
        self.assertTrue(current['summary']['text_changed'])
        self.assertTrue(all(w['retained_tensor_bytes']==0 for w in current['record']['workers']))
        json.dumps(current,allow_nan=False)

    def test_extended_eight_has_separate_aggregate_and_cannot_borrow_four(self):
        four=self.measure();eight=self.measure(suite='extension8')
        self.assertEqual(len(eight['record']['answers']),8)
        self.assertEqual(eight['summary']['forced_decode_positions'],48)
        with self.assertRaisesRegex(ValueError,'ORIGINAL_FOUR'):
            exact_validation(eight['record'],four['record'])

    def test_vendor_math_is_identical_except_declared_import_namespace(self):
        root=Path(__file__).resolve().parents[2]
        manifest=json.loads((root/'optional_effect/src/dcatpfi_effect/vendor-manifest.json').read_bytes())
        for name,row in manifest['files'].items():
            source=(root/row['source']).read_bytes()
            vendor=(root/'optional_effect/src/dcatpfi_effect/_vendor'/f'{name}.py').read_bytes()
            self.assertEqual(hashlib.sha256(source).hexdigest(),row['source_sha256'])
            self.assertEqual(hashlib.sha256(vendor).hexdigest(),row['vendored_sha256'])
            if row['change']=='IMPORT_NAMESPACE_ONLY':
                source=source.replace(b'from tools.nonfinite_effect import',b'from dcatpfi_effect._vendor.nonfinite_effect import')
            self.assertEqual(source,vendor,name)
