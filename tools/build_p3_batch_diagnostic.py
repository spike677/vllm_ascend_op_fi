"""Build a separate diagnostic window without modifying the fixed product."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    text = (ROOT / 'tools/p3_daily_window.py').read_text()
    old = "p3_live_checks.run(w,m,q,REGISTRY['recipes'],names,first,save,root,helper_dir/'p3-target-reference.json')"
    assert text.count(old) == 1
    text = text.replace(old, "p3_batch_diagnostic.run(w,m,q,all_records,save,root,warmup=True)\n            names=()")
    text = text.replace('            import p3_live_checks\n',
                        '            import p3_batch_diagnostic\n')
    compile(text, 'p3_batch_diagnostic_window.py', 'exec')
    (ROOT / 'tools/p3_batch_diagnostic_window.py').write_text(text, encoding='utf-8', newline='\n')
    text = (ROOT / 'tools/prepare_p3_daily_window.py').read_text()
    text = text.replace("ROOT/'tools/p3_daily_window.py'", "ROOT/'tools/p3_batch_diagnostic_window.py'")
    text = text.replace("'p3_live_checks.py','p3-target-reference.json'",
                        "'p3_live_checks.py','p3-target-reference.json','p3_batch_diagnostic.py'")
    compile(text, 'prepare_p3_batch_diagnostic.py', 'exec')
    (ROOT / 'tools/prepare_p3_batch_diagnostic.py').write_text(text, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    build()
