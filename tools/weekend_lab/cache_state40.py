"""Reconcile pre-injection warmup with native controls without mixing batch widths."""
import json
from pathlib import Path

from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from service_plain_review20 import original_args
from service_review20 import OUTPUT, read_archive


def choices(item):
    widths = [len(item[k]) for k in ('prompts', 'tokens', 'text')]
    check(len(set(widths)) == 1 and widths[0] > 0 and all(len(t) == 4 for t in item['tokens']),
          'WARM_WIDTH')
    return [(p, tuple(t), s) for p, t, s in zip(item['prompts'], item['tokens'], item['text'], strict=True)]


def snapshot(tag):
    data, hashes, manifest = read_archive(Path('.codex-tmp/dcat-blue-1215-service-' + tag))
    review = read(OUTPUT / (tag + '-review.json'))
    check(review['archive'] == manifest['archive'] and review['device']['result'] == 'FINISHED'
          and review['release']['removed'] and review['release']['exit'] == 0 and review['guard_ended']
          and review['no_process_after'] == [2, 5], 'WINDOW')
    def get(name):
        return json.loads(data['device/' + name + '.json'])
    def digest(name):
        return hashes['device/' + name + '.json']
    return get, digest, review


def prewarm():
    enabled, _, active = snapshot('qk15')
    original, _, _ = snapshot('qtplain8')
    batch = original('warm-up')['prompts']
    check(len(batch) == 8, 'REFERENCE_WIDTH')
    first = choices(original('warm-up'))
    cli = enabled('identity')['entry']
    archives, pool, variants = {}, [], {}
    for tag, names in (('qtplain8', ['array-%02d' % i for i in range(19)]),
                       ('plainq3', ['array-%02d' % i for i in range(19)]),
                       ('plainq4', ['sequence-%02d-%d' % (i, j) for i in range(19) for j in range(6)])):
        get, digest, run = snapshot(tag)
        original_args(get('completed')['argv'], cli)
        check(not run['plain_preflight']['plugin'] and run['release']['reason'] == 'plain'
              and run['device']['image'] == active['device']['image'], 'PLAIN')
        archives[tag] = run['archive']
        for name in ['warm-up'] + names:
            item = get(name)
            n = len(item['prompts'])
            check(1 <= n <= 8 and item['prompts'] == batch[:n], 'PLAIN_INPUT')
            pool.append((tag, name, digest(name), choices(item)))
    for tag in ('qk15', 'qke15'):
        get, digest, run = snapshot(tag)
        pre = get('initial')
        baseline = get('attempt-0/key_post_int4-dcat/base')
        warm = get('warm-up')
        check(run['build']['sha256'] == active['build']['sha256'] and get('identity')['entry'] == cli
              and run['device']['image'] == active['device']['image'] and warm['prompts'] == batch
              and not pre['active_key'] and pre['inflight'] == 0 and warm['ended'] <= baseline['started']
              and baseline['prompts'] == batch[:3], 'PRIOR_TO_INJECT')
        delta = []
        for i, actual in enumerate(choices(warm)):
            if actual == first[i]:
                continue
            matches = [dict(window=w, case=k, width=len(c), sha256=h)
                       for w, k, h, c in pool if len(c) > i and c[i] == actual]
            delta.append(dict(index=i, tokens=list(actual[1]), text=actual[2],
                              matched_width_8=any(p['width'] == 8 for p in matches), matches=matches))
        archives[tag] = run['archive']
        variants[tag] = dict(warm=digest('warm-up'), differences=delta,
                             initial=digest('initial'), first_idle=digest('attempt-0/key_post_int4-dcat/base'),
                             same_idle=choices(baseline) == first[:3])
    return dict(archives=archives, observations=variants, artifact=active['build']['sha256'],
                matched_by='same prompt, choice index, four tokens and text; widths recorded separately',
                eight_prompt_replies=sum(len(c) == 8 for _, _, _, c in pool),
                qualification_granted=False,
                exact_warmup=not any(v['differences'] for v in variants.values()))


if __name__ == '__main__':
    result = prewarm()
    (OUTPUT / 'qk15-prewarm.json').write_bytes(pack(result))
    for tag, case in result['observations'].items():
        print(tag, case['same_idle'], [(r['index'], sorted({m['width'] for m in r['matches']}))
                                       for r in case['differences']])

def reviewed_state(controls, pressure, joined):
    """Only a separately signed-off development observation may resolve a non-exact control."""
    from cache_review34 import decoded_environment
    review = read(OUTPUT / 'qk15-state-review.json')
    warm = prewarm()
    archives = warm['archives']
    check(warm == read(OUTPUT / 'qk15-prewarm.json') and review['prewarm_sha256'] == sha(pack(warm))
          and review['outputs_sha256'] == controls['outputs_sha256']
          and review['basis'] == 'PLAN v1.8 §5.2' and review['decision'] == 'state_verified'
          and not review['qualification_granted'] and not review['exact_tokens'], 'CACHE_DECISION')
    check(joined['formal'] == 'qk15' and joined['measured'] == 'qke15' and pressure['window'] == 'qkl15'
          and joined['formal_archive'] == archives['qk15'] and joined['measurement_archive'] == archives['qke15']
          and controls['plain'] == 'qtplain8' and controls['archive'] == archives['qtplain8']
          and joined['artifact'] == warm['artifact'], 'CACHE_PAIR')
    check(controls['idle_within_control'] and controls['exact']['idle']
          and not controls['exact']['warm'] and not any(controls['repeat_after_clean'].values())
          and not any(controls['isolated_after_clean'].values())
          and all(x['same_idle'] for x in warm['observations'].values()), 'CACHE_CONTROL')
    for tag in (joined['formal'], joined['measured']):
        _, _, run = snapshot(tag)
        for row in run['validated']:
            check(row['audit'] and row['recovered'] and row['recovery_result'] == 'state_verified'
                  and row['recovery_method'] == 'clean' and all(
                      r['idle_audit'] and all(w['consumed'] and not w['failed'] for w in r['waves'])
                      for r in row['ranks']), 'CACHE_STATE')
            if tag == joined['measured']:
                check(not row['off_token_difference'] and not row['off_text_difference'], 'CACHE_MEASURE')
    tag = pressure['window']
    get, _, run = snapshot(tag)
    check(run['archive'] == pressure['archive'] == review['pressure_archive']
          and {r['public'] for r in pressure['evidence']} == set(joined['variants'])
          and all(all(r['cache'][k] for k in ('baseline_checked', 'active_reset', 'restored_reset'))
                  for r in pressure['evidence']), 'CACHE_PRESSURE')
    formal, _, _ = snapshot(joined['formal'])
    original, _, _ = snapshot(controls['plain'])
    check(formal('identity')['entry'] == get('identity')['entry']
          and choices(get('warm-up')) == choices(original('warm-up'))
          and all(r['audit'] and all(not item['off_token_difference'] and not item['off_text_difference']
                                     for item in r['restored']) for r in run['representatives']),
          'CACHE_LOAD_CONTROL')
    decoded_environment(joined, [f('initial')['identity'] for f in (formal, get)],
                        [read(OUTPUT / (t + '-decode-mapped.json')) for t in (joined['formal'], tag)])
    return review['basis']
