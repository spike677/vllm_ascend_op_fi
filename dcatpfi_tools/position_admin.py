"""Explicit, local administrative operation on a dedicated dummy TP2 instance."""
from pathlib import Path
import json
import hashlib
import traceback
import re
if __package__:
    from . import position_matcher as matcher
else:
    import position_matcher as matcher


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def recognize(plan, recipes, facts):
    require(__debug__, 'OPTIMIZATION_UNSUPPORTED')
    require(hashlib.sha256(Path(matcher.__file__).read_bytes()).hexdigest() == plan['matcher'], 'MATCHER_DRIFT')
    raw = (json.dumps(recipes, sort_keys=True, indent=2, ensure_ascii=False)+'\n').encode()
    require(hashlib.sha256(raw).hexdigest() == plan['registry'], 'RECIPES_DRIFT')
    require(all(r['family'] == plan['model'] and r['detached'] for r in facts), 'DISCOVERY_INCOMPLETE')
    return matcher.match(recipes, facts, 2, plan['profile'], plan['stage'])


def run(call, rpc, save, generate, plan, recipes, facts, before, trial=False):
    rows = recognize(plan, recipes, facts)
    save('decisions', rows)
    drift = sorted(n for n in rows if rows[n] != plan['rows'].get(n))
    require(not drift and set(rows) == set(plan['rows']), 'PREDICTION_DRIFT '+str(drift))
    if not trial:
        return
    ids = {(r['rank'],r['pid']) for r in facts}

    def pause():
        require(call('/pause?mode=wait&clear_cache=false', {})['status']=='paused', 'PAUSE_FAILED')

    def resume():
        require(call('/resume', {})['status']=='resumed', 'RESUME_FAILED')

    def control(action):
        result = rpc('position14', action, name, site)
        save(key+'-'+action,result)
        require(len(result)==2 and {(r['rank'],r['pid']) for r in result}==ids, 'WORKER_DRIFT')
        return result

    for name,row in rows.items():
        require(re.fullmatch('[a-zA-Z0-9_.-]+',name) is not None, 'INVALID_NAME')
        for index,site in enumerate(row['trials']):
            require(row['candidate'] and index<3,'INVALID_TRIAL')
            key = name+'--'+str(index)
            save('state',dict(phase=name, site=site, index=index))
            pause()
            opened = control('arm')
            errors = [w['error'] for w in opened if 'error' in w]
            fault = None
            if not errors:
                resume()
                try:
                    fault = generate(key+'-fault')
                except Exception:
                    errors.append(traceback.format_exc()[-1000:])
                pause()
            closed = control('close')
            require(all(w.get('restored') and w.get('name')==name and w.get('site')==site
                        for w in closed), 'RECOVERY_REQUIRED '+key)
            resume()
            after = generate(key+'-restored')
            save(key+'-outcome',dict(error=errors, baseline=before, fault=fault, after=after))
            require(after==before,'RECOVERY_MISMATCH '+key)
            call('/health')
