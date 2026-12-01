import unittest
from fault_injection.sites.fia28_query_partition import MECHANISM,EXTERNAL_MECHANISM,FIA28QueryPartitionSite
from demoncat.runtime.vllm_ascend.worker_extension.external_provider import ExternalSite,ExternalFaultConfig,external_site,factory_sha256
import test_external_provider as fixture

class ProxyNameTests(unittest.TestCase):
    setUp=fixture.ExternalProviderTests.setUp
    install=fixture.ExternalProviderTests.install
    def test_explicit_proxy_name_without_old_alias(self):
        self.assertEqual(MECHANISM,'28.fia.query_partition_proxy')
        self.assertEqual(EXTERNAL_MECHANISM,'external.row28_legal_query32_proxy')
        spec=ExternalSite(EXTERNAL_MECHANISM,FIA28QueryPartitionSite,factory_sha256(FIA28QueryPartitionSite),self.actual)
        self.install(spec)
        self.assertIs(external_site(self.worker,EXTERNAL_MECHANISM,validate=True).factory,FIA28QueryPartitionSite)
        self.assertIsNone(external_site(self.worker,'external.row28_legal_query32'))
        self.assertIsNone(external_site(self.worker,'fia28_query_partition'))
        self.assertEqual(ExternalFaultConfig('external','row28_legal_query32_proxy').mechanism,EXTERNAL_MECHANISM)

if __name__=='__main__':unittest.main()
