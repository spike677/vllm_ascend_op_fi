"""Score only a complete leading integer from each four-token B8 sorting answer."""
import re
import sys
import zipfile
from review_d032_19 import collect, DIR
from q4_compare19 import KIT, check, digest, read, pack


def minimum(prompt):
    match=re.fullmatch(r'Sort these integers in ascending order: (\d+(?:, \d+)+)\. Answer:',prompt)
    check(match is not None,'PROMPT_FORMAT')
    return min(map(int,match[1].split(', ')))


def first_number(text):
    match=re.match(r'^\s*(-?\d+)(?=\s*(?:,|\.(?!\d)))',text)
    return int(match[1]) if match else None


def review(path):
    source=read(path)
    folder,idx=collect(source['revision'],'device')
    check(idx['archive_sha256']==source['archive_sha256'] and idx['state']==source['state'],'SOURCE')
    prompts=folder.parent/'in/prompts.json'
    with zipfile.ZipFile(KIT) as package:
        check(prompts.read_bytes()==package.read('profiles/qbatch-r2/request.json'),'PROMPTS')
    questions=read(prompts)['prompt']
    check(len(questions)==len(set(questions))==8,'QUESTIONS')
    correct=[minimum(q) for q in questions]
    cases={}
    def phase(label):
        name=label+'eight.json'
        items=read(folder/name)
        check(len(items)==8 and all(len(i['tokens'])==4 and i['finish']=='length' for i in items),'LENGTH')
        values=[first_number(r['text']) for r in items]
        return dict(file=name,sha256=digest(folder/name),observed=values,raw=[r['text'] for r in items],
                    correct=sum(a==b for a,b in zip(values,correct)),unscored=values.count(None))
    baseline=phase('baseline-')
    for row in source['results']:
        name=row['summary']['name']
        during=phase(name+'-fault-')
        after=phase(name+'-off-')
        b8,=[t for t in row['timeline'] if t['batch']=='eight']
        check(sum(a!=b for a,b in zip(baseline['raw'],during['raw']))==b8['answers_changed'],'ANSWERS')
        cases[name]=dict(during=during,after=after,off_tokens_equal=not b8['off_mismatches'])
    result=dict(receipt=digest(path),archive=source['archive_sha256'],status=idx['state']['phase'],
                prompts=questions,expected_first=correct,baseline=baseline,cases=cases,
                criterion='first integer followed by comma or period',full_answer_scored=False,
                qualification_granted=False)
    dest=DIR/('row10-q4-'+source['revision']+'-answers.json')
    raw=pack(result)
    check(not dest.exists() or dest.read_bytes()==raw,'RESULT_DRIFT')
    dest.write_bytes(raw)
    print(dest.name,[(n,v['during']['correct'],v['after']['correct']) for n,v in cases.items()])


if __name__=='__main__':
    from pathlib import Path
    review(Path(sys.argv[1]))
