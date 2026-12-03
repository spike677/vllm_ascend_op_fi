"""Private-network KV persistent example; actual engine page release barrier."""
import os
from pathlib import Path
from external_kv_page_probe import KVPageExtension
from external_persistent_product_probe import PersistentExampleExtension,main


from demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_pages import KVProductExtension as ProductKVPages

class KVProductExtension(PersistentExampleExtension,ProductKVPages):
    pass


if __name__=='__main__':
    root=Path('/evidence/owned-plugin');meta=root/'dcat_page_probe-0.0.0.dist-info';meta.mkdir(parents=True)
    (meta/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
    (meta/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
    os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['DCAT_V2_KV_PAGE_PROBE']='1';os.environ['DCAT_V2_KV_PRODUCT']='1'
    main(extension='external_kv_product_probe.KVProductExtension',variant='kv_value_cell')
