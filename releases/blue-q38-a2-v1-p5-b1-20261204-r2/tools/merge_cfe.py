"""Append reviewed CFE bytes without rewriting a deployment's legacy catalog."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def inventory(raw, *, allow_existing_duplicates=False, warnings=None):
    # Parse only the identity-bearing lines; never normalize/re-serialize CFE.
    text = raw.decode('utf-8-sig')
    sections, mechanisms = set(), set()
    current = None
    for number, line in enumerate(text.splitlines(), 1):
        header = re.fullmatch(r'\s*\[\s*([^\[\]]+?)\s*\]\s*(?:[#;].*)?', line)
        if header:
            current = header[1].strip()
            if current in sections:
                if not allow_existing_duplicates:
                    raise ValueError('CFE_DUPLICATE_SECTION:' + current)
                if warnings is not None:
                    warnings.append(dict(code='CFE_EXISTING_DUPLICATE_SECTION', name=current, line=number))
            sections.add(current)
            continue
        field = re.match(r'^\s*mechanism\s*=\s*(.*?)\s*$', line)
        if field:
            if current is None or not field[1]:
                raise ValueError('CFE_MECHANISM_OUTSIDE_SECTION_OR_EMPTY')
            if field[1] in mechanisms:
                if not allow_existing_duplicates:
                    raise ValueError('CFE_DUPLICATE_MECHANISM:' + field[1])
                if warnings is not None:
                    warnings.append(dict(code='CFE_EXISTING_DUPLICATE_MECHANISM', name=field[1], line=number))
            mechanisms.add(field[1])
    return sections, mechanisms


def merge(existing, addition):
    warnings = []
    old_sections, old_names = inventory(existing, allow_existing_duplicates=True, warnings=warnings)
    sections, names = inventory(addition)
    if not sections or not names:
        raise ValueError('CFE_ADDITION_EMPTY')
    if old_sections & sections:
        raise ValueError('CFE_SECTION_CONFLICT:' + ','.join(sorted(old_sections & sections)))
    if old_names & names:
        raise ValueError('CFE_MECHANISM_CONFLICT:' + ','.join(sorted(old_names & names)))
    # A BOM is allowed at the start of either input, never in the middle of output.
    suffix = addition.removeprefix(b'\xef\xbb\xbf')
    separator = b'' if not existing or existing.endswith(b'\n') else b'\n'
    result = existing + separator + suffix
    assert result[:len(existing)] == existing
    return result, dict(original_bytes=len(existing), appended_sections=len(sections),
                       appended_mechanisms=len(names), original_bytes_preserved=True,
                       warnings=warnings)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--existing', required=True); p.add_argument('--addition', required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--output'); g.add_argument('--check', action='store_true')
    a = p.parse_args(argv)
    try:
        old, new = Path(a.existing).read_bytes(), Path(a.addition).read_bytes()
        result, report = merge(old, new)
        report.update(status='CHECKED' if a.check else 'MERGED',
                      existing_sha256=hashlib.sha256(old).hexdigest(),
                      addition_sha256=hashlib.sha256(new).hexdigest(),
                      output_sha256=hashlib.sha256(result).hexdigest(), output_bytes=len(result))
        if not a.check:
            # Exclusive creation also prevents overwriting either input.
            with Path(a.output).open('xb') as f:
                f.write(result)
            report['output'] = str(Path(a.output).resolve())
        print(json.dumps(report, ensure_ascii=False, sort_keys=True)); return 0
    except (OSError, ValueError) as e:
        print(json.dumps(dict(status='REFUSED', error=str(e)), ensure_ascii=False)); return 4


if __name__ == '__main__':
    raise SystemExit(main())
