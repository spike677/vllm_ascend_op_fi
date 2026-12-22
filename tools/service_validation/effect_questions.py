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
