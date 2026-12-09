"""Filters restrict discovered targets; they never introduce a target."""
import fnmatch
import re


def normalize(value):
    if value is None:
        return None
    if not isinstance(value, dict) or not value or set(value) - {'layers', 'module_glob'}:
        raise ValueError('B3_TARGET_FILTER_FIELDS')
    result = {}
    if 'layers' in value:
        text = value['layers']
        if not isinstance(text, str) or not re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*', text):
            raise ValueError('B3_TARGET_FILTER_LAYERS')
        intervals = []
        for piece in text.split(','):
            ends = list(map(int, piece.split('-')))
            lo, hi = ends[0], ends[-1]
            if not 0 <= lo <= hi <= 100000:
                raise ValueError('B3_TARGET_FILTER_LAYERS')
            intervals.append((lo, hi))
        result['layers'] = ','.join(str(a) if a == b else f'{a}-{b}' for a, b in sorted(set(intervals)))
    if 'module_glob' in value:
        pattern = value['module_glob']
        if not isinstance(pattern, str) or not pattern or len(pattern) > 512 or any(c.isspace() for c in pattern):
            raise ValueError('B3_TARGET_FILTER_GLOB')
        result['module_glob'] = pattern
    return result


def select(pairs, value):
    value = normalize(value)
    if value is None:
        return list(pairs)
    intervals = [list(map(int, p.split('-'))) for p in value.get('layers', '').split(',') if p]
    def matches(path):
        if intervals:
            numbers = re.findall(r'(?:^|\.)layers\.(\d+)(?:\.|$)', path)
            if len(numbers) != 1 or not any(v[0] <= int(numbers[0]) <= v[-1] for v in intervals):
                return False
        return fnmatch.fnmatchcase(path, value.get('module_glob', '*'))
    selected = [(name, obj) for name, obj in pairs if matches(name)]
    if not selected:
        raise ValueError('B3_TARGET_FILTER_EMPTY')
    return selected
