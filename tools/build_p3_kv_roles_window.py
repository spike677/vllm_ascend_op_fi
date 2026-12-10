"""Build a source-pinned original-image KV role window; no product mutation."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    source=(ROOT/'tools/p3_roles_window.py').read_text()
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    replace('    if profile=="026":IMAGE=', '    assert profile=="026","KV_BARRIER_NEW_STACK_NOT_REVIEWED"\n    if profile=="026":IMAGE=')
    replace("'--enforce-eager','--no-enable-prefix-caching'", "'--enforce-eager','--no-async-scheduling','--no-enable-prefix-caching'")
    replace('export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19596',
        'export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19596\nexport DCAT_B3_KV_ENGINE=1')
    # Full original-image cohort shares the same reviewed synchronous barrier.
    compile(source,'p3_full_barrier_roles_window.py','exec')
    (ROOT/'tools/p3_full_barrier_roles_window.py').write_text(source,encoding='utf8',newline='\n')
    full=(ROOT/'tools/prepare_p3_roles_window.py').read_text().replace("ROOT/'tools/p3_roles_window.py'","ROOT/'tools/p3_full_barrier_roles_window.py'")
    full=full.replace("choices=['qwen4','026']","choices=['026']")
    compile(full,'prepare_p3_full_barrier_roles_window.py','exec')
    (ROOT/'tools/prepare_p3_full_barrier_roles_window.py').write_text(full,encoding='utf8',newline='\n')
    replace("            p3_live_checks.run(w,m,q,REGISTRY['recipes'],[v['public_name'] for v in REGISTRY['recipes'].values()],first,save,root,helper_dir/'p3-target-reference.json')",
        "            from fault_injection.b3.recipes import recipe\n            kv_names=[v['public_name'] for k,v in REGISTRY['recipes'].items() if recipe(k)[0]['kind'] in ('kv','native_kv')]\n            save(kv_engine_barrier=True,async_scheduling=False,selected_role_names=kv_names)\n            p3_live_checks.run(w,m,q,REGISTRY['recipes'],kv_names,first,save,root,helper_dir/'p3-target-reference.json')")
    compile(source,'p3_kv_roles_window.py','exec')
    (ROOT/'tools/p3_kv_roles_window.py').write_text(source,encoding='utf8',newline='\n')
    launch=(ROOT/'tools/prepare_p3_roles_window.py').read_text().replace("ROOT/'tools/p3_roles_window.py'","ROOT/'tools/p3_kv_roles_window.py'")
    launch=launch.replace("choices=['qwen4','026']","choices=['026']")
    compile(launch,'prepare_p3_kv_roles_window.py','exec')
    (ROOT/'tools/prepare_p3_kv_roles_window.py').write_text(launch,encoding='utf8',newline='\n')
if __name__=='__main__':main()
