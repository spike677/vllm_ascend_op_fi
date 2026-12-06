import unittest
from launch_contract import validate

class LaunchTests(unittest.TestCase):
    def test_docker_exec_does_not_inherit_service_shell_exports(self):
        script='export DCAT_B3_PORT=12345 DCAT_B3_URL=http://127.0.0.1:12345 DCAT_B3_MODE=acceptance DCAT_B3_ACCEPTANCE_AUTHORITY=evidence-only\nexec python server --port 12345'
        args=['docker','run','--name','own']
        with self.assertRaisesRegex(ValueError,'EXEC_CONTROL_URL'):validate(args,script,12345,'own')
        args+=['-e','DCAT_B3_URL=http://127.0.0.1:12345']
        self.assertEqual(validate(args,script,12345,'own')['status'],'PASSED')
        with self.assertRaisesRegex(ValueError,'SERVICE_PORT'):validate(args,script.replace('--port 12345','--port 12346'),12345,'own')
        with self.assertRaisesRegex(ValueError,'EXPLICIT_UNIQUE'):validate(args+args[-2:],script,12345,'own')

    def test_daily_comparison_does_not_silently_enable_acceptance(self):
        args=['docker','run','--name','own','-e','DCAT_B3_URL=http://127.0.0.1:12345']
        script='export DCAT_B3_PORT=12345 DCAT_B3_MODE=daily\nexec python server --port 12345'
        self.assertEqual(validate(args,script,12345,'own',mode='daily')['mode'],'daily')
        with self.assertRaisesRegex(ValueError,'ACCEPTANCE_STARTUP'):validate(args,script,12345,'own')
        with self.assertRaisesRegex(ValueError,'DAILY_STARTUP'):validate(args,script+'\nexport DCAT_B3_ACCEPTANCE_AUTHORITY=evidence-only',12345,'own',mode='daily')
        with self.assertRaisesRegex(ValueError,'WINDOW_MODE'):validate(args,script,12345,'own',mode='unknown')

if __name__=='__main__':unittest.main()
