"""Recheck the aggregate of real and measured projection-output routes."""

def review(joined, checker):
    require, PUBLIC = checker.require, checker.PUBLIC
    recipe_check, SHARED, HEAD = checker.recipe_check, checker.SHARED, checker.HEAD
    require(not joined['qualification_granted'] and set(joined['variants']) == {PUBLIC},
            'OUTPUT_NOT_QUALIFIED')
    item = joined['variants'][PUBLIC]
    micro = recipe_check(item['recipe'])
    require(set(item['routes']) == {'dcat','cfe'} and set(item['samples']) == {'0','1'}
            and all(item['samples'].values()), 'OUTPUT_MISSING_PATH')
    for route in [*item['routes'].values(), item['measurement']]:
        proof = route['nonfinite']
        require(route['audit'] is True and proof['verified'] is True
                and proof['intermediate_overflow_proven'] is False
                and set(proof['by_rank']) == {'0','1'}, 'OUTPUT_PATH_PROOF')
        for key, r in proof['by_rank'].items():
            require(r['valid_rows'] == r['received'] == r['changed'] > 0
                    and not r['failed'] and r['hits'] > 0
                    and r['reader'] == (SHARED if micro else HEAD)
                    and r['global_column'] == (None if micro else int(key)*124160),
                    'OUTPUT_RECEIVED')
    return '效果代理'
