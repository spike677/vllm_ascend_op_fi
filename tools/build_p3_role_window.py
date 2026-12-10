"""Build all-role-only controller, separate from the running R1 controller."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    source=(ROOT/'tools/p3_daily_window.py').read_text()
    def replace(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    replace("        validation_sha=w.save('validation.json',validation)","""        import p3_role_profiles
        validation_sha=p3_role_profiles.configure(root,all_records,REGISTRY['recipes'])
        native=BASE/'b2-screenshot-r2-20261205/release/native/libdcat_postwrite.so'
        assert digest(native)==p3_role_profiles.NATIVE_SHA,'NATIVE_ARTIFACT_CHANGED'
        save(role_only=True,planned_names=[],remaining_names=[])
""")
    replace("'--enforce-eager','--no-enable-prefix-caching','--language-model-only','--max-model-len','8192'", "'--enforce-eager','--no-enable-prefix-caching','--limit-mm-per-prompt','{\"image\":1,\"video\":0}','--max-model-len','8192'")
    replace('export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19596',
        'export DCAT_B3_AUTHORITY=dedicated-candidate DCAT_B3_MODE=daily DCAT_B3_PORT=19596\nexport DCAT_B3_NATIVE_LIBRARY=/native/libdcat_postwrite.so DCAT_B3_NATIVE_SHA256=d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274')
    replace("            '/home/models/Eco-Tech/Qwen3.8-27B-w8a8:/model:ro'", "            str(native.parent)+':/native:ro','/home/models/Eco-Tech/Qwen3.8-27B-w8a8:/model:ro'")
    replace("p3_live_checks.run(w,m,q,REGISTRY['recipes'],names,first,save,root,helper_dir/'p3-target-reference.json')", "p3_live_checks.run(w,m,q,REGISTRY['recipes'],[v['public_name'] for v in REGISTRY['recipes'].values()],first,save,root,helper_dir/'p3-target-reference.json')\n            names=()")
    compile(source,'p3_roles_window.py','exec');(ROOT/'tools/p3_roles_window.py').write_text(source,encoding='utf-8',newline='\n')
    launch=(ROOT/'tools/prepare_p3_daily_window.py').read_text().replace("ROOT/'tools/p3_daily_window.py'","ROOT/'tools/p3_roles_window.py'")
    launch=launch.replace("'p3_live_checks.py','p3-target-reference.json'","'p3_live_checks.py','p3-target-reference.json','p3_role_profiles.py'")
    compile(launch,'prepare_p3_roles_window.py','exec');(ROOT/'tools/prepare_p3_roles_window.py').write_text(launch,encoding='utf-8',newline='\n')
    print('P3_ROLE_ONLY_CONTROLLER_BUILT')

if __name__=='__main__':main()
