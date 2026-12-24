"""Frozen at launch. Score only the first answer, never search the explanation."""
import re

QUESTIONS = (
    ('arithmetic','2 + 3 = 5\n4 + 4 = 8\n7 + 6 =','13'),
    ('arithmetic','3 x 4 = 12\n5 x 5 = 25\n6 x 7 =','42'),
    ('arithmetic','10 - 1 = 9\n7 - 4 = 3\n19 - 7 =','12'),
    ('arithmetic','8 / 2 = 4\n9 / 3 = 3\n24 / 6 =','4'),
    ('fact','The capital of France is Paris.\nThe capital of Japan is','Tokyo'),
    ('fact','France -> Paris\nJapan -> Tokyo\nItaly ->','Rome'),
    ('fact','The chemical symbol for oxygen is O.\nThe chemical symbol for gold is','Au'),
    ('fact','One hour has 60 minutes.\nOne week has 7 days.\nOne minute has','60'),
    ('reasoning','Monday, Tuesday, Wednesday, Thursday,','Friday'),
    ('reasoning','2, 4, 6, 8, 10,','12'),
    ('reasoning','Opposites: up -> down, left -> right, hot ->','cold'),
    ('reasoning','1, 2, 4, 8, 16, 32,','64'),
)


def answers(texts):
    out=[]
    for (category,prompt,answer),s in zip(QUESTIONS,texts,strict=True):
        m=re.match(r'\s*([+-]?\d+(?:\.\d+)?|[A-Za-z]+)(?![\w]|\.\d)',s)
        token=m.group(1) if m else None
        correct=bool(token and (token==answer if answer=='Au' else token.casefold()==answer.casefold()))
        out.append(dict(category=category,prompt=prompt,answer=answer,first=token,correct=correct))
    return out

# Short Chinese continuations, same prompt and seed for both temperatures.
GLYPHS=('effect.rare_char','effect.script_mix','effect.script_mix.hangul','effect.script_mix.cyrillic')
PASSAGES=('春日的早晨，我推开窗户，看见山坡上',
          '夏夜的星空格外明亮，河边的萤火虫',
          '秋天的傍晚，老街上的灯笼渐次亮起，石桥边的',
          '冬雪初晴，一列火车穿过安静的小镇，远处')


def glyph_payload(model,mode,i):
    paired=mode in ('mixed','long')
    j=i//2 if paired else i
    return dict(model=model,prompt=PASSAGES[j],max_tokens=256 if mode=='long' else 48,temperature=(
        0 if mode=='one' or paired and i%2==0 else 0.85),seed=42+j,
        top_p=1.,return_token_ids=True)
