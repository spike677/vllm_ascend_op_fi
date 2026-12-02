"""Read-only actual EngineCore page association and release barrier census."""
import os
from pathlib import Path
from external_persistent_census import CensusExtension,main as census_main


from demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_pages import KVPageExtension


if __name__=='__main__':
    # A private importlib-metadata entry point in this task's evidence mount.
    # It is not installed into the base image or other services.
    root=Path('/evidence/owned-plugin');meta=root/'dcat_page_probe-0.0.0.dist-info';meta.mkdir(parents=True)
    (meta/'METADATA').write_text('Metadata-Version: 2.1\nName: dcat-page-probe\nVersion: 0.0.0\n')
    (meta/'entry_points.txt').write_text('[vllm.general_plugins]\ndcat_page_probe = demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register\n')
    os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')
    os.environ['DCAT_V2_KV_PAGE_PROBE']='1'
    census_main(extension='external_kv_page_probe.KVPageExtension')
