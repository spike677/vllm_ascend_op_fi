import hashlib,json,tempfile,unittest
from pathlib import Path
from collect_effect_run import selected_receipts
from summarize_closed_item import report_item


class Collection(unittest.TestCase):
    def test_batch_negatives_are_preserved_and_not_masked_by_precondition(self):
        import copy
        zero=[dict(rank=r,leases=0,owners=0,bindings=0,wrappers=0) for r in (0,1)]
        single=dict(normal=dict(choices=[1]),fault=dict(choices=[1]),status=dict(requests=[dict(ranks=[
            dict(rank=r,status='NOT_INJECTED',coverage=dict(applied=0),reasons=['DECODE_BATCH_SIZE_ONE']) for r in (0,1)])]),audit=zero)
        report=dict(mechanism='quant.batch_shared_scale',status='HTTP_FROZEN_BATCH_THREE_CYCLES_COMPLETE',batch_single_negative=single)
        negative=dict(mechanism='quant.batch_shared_scale',health_http=200,resources=zero,
            nonserial_canary=dict(exit_code=4,refusal_codes=['PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1']),
            serial_missing_permit=dict(audit=zero,missing_permit_cli=dict(exit_code=4,error_type='ProductContractRefused',
                refusals=[dict(rank=r,code='ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT') for r in (0,1)])))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);p=root/'negative.json'
            def mapping(value):
                p.write_text(json.dumps(value));return {'product_batch_canary_negative.json':dict(local=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())}
            item,ref=report_item(report,report['mechanism'],root,mapping(negative))
            self.assertEqual(item['missing_permit']['exit_code'],4);self.assertEqual(ref['sha256'],hashlib.sha256(p.read_bytes()).hexdigest())
            for mutate in (lambda n:n['serial_missing_permit']['missing_permit_cli']['refusals'].pop(),
                           lambda n:n['serial_missing_permit']['missing_permit_cli']['refusals'][0].update(code='PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1'),
                           lambda n:n['resources'][0].update(wrappers=1)):
                bad=copy.deepcopy(negative);mutate(bad)
                with self.assertRaisesRegex(ValueError,'BATCH_NEGATIVE'):report_item(report,report['mechanism'],root,mapping(bad))
            m=mapping(negative);p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'NEGATIVE_SHA'):report_item(report,report['mechanism'],root,m)
            with self.assertRaisesRegex(ValueError,'BATCH_NOT_CLOSED'):
                report_item(dict(report,status='STARTED'),report['mechanism'],root,m)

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
            record['identity']=dict(mechanism='quant.batch_shared_scale');p.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'SEPARATE_NEGATIVE'):selected_receipts(root,p.name)
            (root/'product_batch_canary_negative.json').write_text('{}')
            self.assertIn('product_batch_canary_negative.json',selected_receipts(root,p.name))
            record.pop('identity');p.write_text(json.dumps(record))
            completed=root/'completed.json';completed.write_text(json.dumps(record))
            certificate=dict(schema='dcat.item.closing.v1',mechanism='a',completed_result=dict(path='/evidence/completed.json',sha256=hashlib.sha256(completed.read_bytes()).hexdigest()))
            proof=root/'proof.json';proof.write_text(json.dumps(certificate))
            record.update(identity=dict(mechanism='a'),service_closing=dict(path='/evidence/proof.json',sha256=hashlib.sha256(proof.read_bytes()).hexdigest()))
            p.write_text(json.dumps(record))
            self.assertIn('completed.json',selected_receipts(root,p.name))
            completed.write_text('{}')
            with self.assertRaisesRegex(ValueError,'DEPENDENCY_SHA'):selected_receipts(root,p.name)
            record.pop('service_closing');p.write_text(json.dumps(record))
            (root/'EFFECT-RAW-a-2.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'SHA_MISMATCH'):selected_receipts(root,p.name)
            record.pop('reopen_scope');p.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'THREE_COMPLETE'):selected_receipts(root,p.name)
            with self.assertRaisesRegex(ValueError,'FLAT_EFFECT'):selected_receipts(root,'../effect_a.json')
