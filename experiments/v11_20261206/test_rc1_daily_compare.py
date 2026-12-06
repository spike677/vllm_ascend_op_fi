import copy,json,tempfile,unittest
from pathlib import Path
from rc1_daily_compare import pair,deployment


class DailyCompareTests(unittest.TestCase):
    def test_deployment_only_normalizes_owned_locations_and_container_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a';b=Path(tmp)/'b';a.mkdir();b.mkdir()
            args=['docker','run','--name','one','--device','/dev/davinci2','-v','/old:/candidate:ro','-v','/old-evidence:/evidence:rw','-v','/model:/model:ro','image:fixed']
            for path in (a,b):(path/'launch.sh').write_text('exec serve --max-model-len 8192')
            (a/'launch.json').write_text(json.dumps(args));other=[x.replace('one','two').replace('/old:', '/new:').replace('/old-evidence:','/new-evidence:') for x in args]
            (b/'launch.json').write_text(json.dumps(other));self.assertEqual(deployment(a),deployment(b))
            (b/'launch.sh').write_text('exec serve --max-model-len 4096');self.assertNotEqual(deployment(a),deployment(b))

    def sample(self):
        return dict(request=dict(request_id='a',prompt='same',seed=42,max_tokens=4),
                    choices=[dict(index=0,text='same')],hashes={0:['a'*64],1:['a'*64]},nonfinite=False)

    def test_only_request_identifier_may_change(self):
        a=self.sample();b=copy.deepcopy(a);b['request']['request_id']='b';pair(a,b)
        for field,value in [('prompt','other'),('seed',43),('max_tokens',8)]:
            bad=copy.deepcopy(b);bad['request'][field]=value
            with self.assertRaisesRegex(ValueError,'REQUEST_CHANGED'):pair(a,bad)

    def test_same_text_or_nonfinite_status_never_substitutes_for_full_hash(self):
        for nonfinite in (False,True):
            a=self.sample();a['nonfinite']=nonfinite;b=copy.deepcopy(a);b['hashes'][1]=['b'*64]
            with self.assertRaisesRegex(ValueError,'FULL_LOGITS_BYTES_CHANGED'):pair(a,b)


if __name__=='__main__':unittest.main()
