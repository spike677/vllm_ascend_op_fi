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

if __name__=='__main__':unittest.main()
