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
            delta.append(dict(index=i, tokens=actual[1], text=actual[2],
                              matched_width_8=any(p['width'] == 8 for p in matches), matches=matches))
        archives[tag] = run['archive']
        variants[tag] = dict(warm=digest('warm-up'), differences=delta,
                             initial=digest('initial'), first_idle=digest('attempt-0/key_post_int4-dcat/base'),
                             same_idle=choices(baseline) == first[:3])
    return dict(archives=archives, observations=variants, artifact=active['build']['sha256'],
                matched_by='same prompt, choice index, four tokens and text; widths recorded separately',
                eight_prompt_replies=sum(len(c) == 8 for _, _, _, c in pool),
                qualification_granted=False, exact_warmup=False)


if __name__ == '__main__':
    result = prewarm()
    (OUTPUT / 'qk15-prewarm.json').write_bytes(pack(result))
    for tag, case in result['observations'].items():
        print(tag, case['same_idle'], [(r['index'], sorted({m['width'] for m in r['matches']}))
                                       for r in case['differences']])
