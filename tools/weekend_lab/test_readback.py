from v4_1214 import *
import contextlib,io,tempfile,unittest,os
from unittest.mock import patch
sys.path.insert(0,str(ROOT))
from dcatpfi_tools import position_cli as api,b3_cli
from dcatpfi_tools.position_view import view


class Views(unittest.TestCase):
    def test_archived(self):
        path=OUT/'capability-records.json'
        original=sha(path.read_bytes())
        for slot in ('v4','v41'):
            row=next(r for r in api.load(path)['records'] if r['slot']==slot and not r['stale'])
            cfg=dict(slot=slot,path=str(path),deployment_identity=row['deployment_identity'])
            with tempfile.TemporaryDirectory() as d:
                report=Path(d)/'detail.json'
                config=Path(d)/'deploy.json'
                facts=api.load(BASE/('dcat-blue-1214-'+slot+'-entry-r2')/'census14-end.json')
                cfg.update(api.reports(cfg,facts,report))
                api.write(config,cfg)
                with patch.dict(os.environ,DCAT_CAPABILITY_DEPLOYMENT=str(config),DCAT_B3_OPERATIONS=d),patch.object(
                        b3_cli,'call',side_effect=AssertionError('NETWORK')) as transport:
                    for words in (['list'],['show','quant.batch_scale_crowding'],['show','quant.requant_path']):
                        with contextlib.redirect_stdout(io.StringIO()) as out:
                            self.assertEqual(b3_cli.main(words),0)
                        self.assertIn('JSON_FILE=',out.getvalue())
                        if len(words)==1:self.assertNotIn('· 可用',out.getvalue())
                        elif words[1].endswith('crowding'):self.assertIn('BATCH_SHARED_REQUIRES_MULTIPLE_SEQUENCES',out.getvalue())
                        else:self.assertIn('下一步',out.getvalue())
                    transport.assert_not_called()
                report.write_bytes(b'{}')
                self.assertRaisesRegex(ValueError,'REPORT_DRIFT',view,config,'quant.saturation')
                cfg['deployment_identity']['image_sha256']='0'*64
                config.write_bytes(pack(cfg))
                self.assertRaisesRegex(ValueError,'IDENTITY_MISMATCH',view,config)
        self.assertEqual(original,sha(path.read_bytes()))


if __name__=='__main__':unittest.main()
