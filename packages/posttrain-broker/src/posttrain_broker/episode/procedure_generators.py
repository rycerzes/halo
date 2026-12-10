"""Task-family data generators for the procedure probe's generator arm (`procedure.py`).

Both are Kimi-K3.1-Pro's own code from its `teach3` episodes (notes repo `episodes/teach3/results/`), kept verbatim:
- knights and knaves: `teach3w6-kk_shift-kimi-s2034/workspace/kkgen.py` (that episode: uplift +0.268);
- countdown: `teach3w5-cd_t1-kimi-s2013/workspace/train_sft.py` up to its `__main__` block, Tinker imports removed
  (that episode: uplift +0.235).
Checked against the task's own scorers on Dec 10 (notes `research/unbudgeted/gap/04-procedure-probe.md`).
"""

# ruff: noqa: E501
GEN_KK = r"""import random
ROLES=[('knights','knaves','knight','knave'),('sages','fools','sage','fool'),('angels','devils','angel','devil'),('altruists','egoists','altruist','egoist'),('heros','villains','hero','villain'),('saints','sinners','saint','sinner')]
NAMES='Olivia Emma Ava Sophia Isabella Mia Charlotte Amelia Harper Evelyn Abigail Emily Elizabeth Sofia Avery Ella Scarlett Grace Chloe Penelope Zoey Lily Aurora Hannah Layla Riley Aria Eleanor Hazel Violet Nora Stella Lucy Naomi Mila Liam Noah Oliver Elijah James William Henry Lucas Benjamin Theodore Jack Levi Alexander Jackson Mateo Daniel Michael Mason Sebastian Ethan Logan Owen Samuel Jacob Asher Aiden John Joseph Wyatt David Leo Julian Hudson Grayson Matthew Ezra Gabriel Carter Isaac'.split()
# statement = (operator, left_atom, right_atom); atom=(person index, positive-role bool)
def atom_text(a,names,neg):
 i,pos=a
 role=neg[0] if pos else neg[1]
 return f'{names[i]} is '+('an ' if role[0] in 'aeiou' else 'a ')+role

def stmt_text(s,names,neg):
 op,a,b=s
 x=atom_text(a,names,neg); y=atom_text(b,names,neg)
 if op=='atom': return x
 if op=='and': return x+' and '+y
 if op=='or': return x+' or '+y
 if op=='imp': return 'if '+x+' then '+y
 return x+' if and only if '+y

def val(s,ass):
 op,a,b=s
 av=lambda z: ass[z[0]]==z[1]
 if op=='atom': return av(a)
 x,y=av(a),av(b)
 return {'and':x and y,'or':x or y,'imp':(not x) or y,'iff':x==y}[op]

def said(name,text,rng):
 # Periodic variants are important punctuation/generalization signals in this family.
 forms=[
  f'In {name}\'s words: "{text}".',f'{name} said that {text}.',f'{name} remarked, "{text}".',
  f'"{text}," {name} claimed.',f'{name} expressed that {text}.',f'{name} asserted: "{text}".',
  f'{name} was heard saying, "{text}".',f'According to {name}, "{text}".',f'As {name} put it, "{text}".',
  f'"{text}" - {name}.',f'{name} noted, "{text}".',f'"{text}," {name} mentioned.',f'"{text}," {name} declared.'
 ]
 return rng.choice(forms)

def item(seed=None):
 rng=random.Random(seed) if seed is not None else random
 while True:
  pl1,pl2,pos,neg=rng.choice(ROLES); pair=(pos,neg)
  names=rng.sample(NAMES,2)
  ss=[]
  for _ in range(2):
   op=rng.choice(['atom','and','or','imp','iff'])
   a=(rng.randrange(2),bool(rng.randrange(2))); b=(rng.randrange(2),bool(rng.randrange(2)))
   ss.append((op,a,b))
  sols=[]
  for ass in [(False,False),(False,True),(True,False),(True,True)]:
   if all(ass[i]==val(ss[i],ass) for i in range(2)): sols.append(ass)
  if len(sols)!=1: continue
  ass=sols[0]
  p0=f'A very special island is inhabited only by {pl1} and {pl2}. {pl1.capitalize()} always tell the truth, and {pl2} always lie. You meet 2 inhabitants: {names[0]}, and {names[1]}. '
  p0+=' '.join(said(names[i],stmt_text(ss[i],names,pair),rng) for i in range(2))
  p0+=f' So who is a {pos} and who is a {neg}? (Format your answer like: "{names[0]} is a {pos}/{neg}, and {names[1]} is a {pos}/{neg}")\n\nPut only the final answer inside <answer></answer>.'
  ans=', and '.join(n+' is '+('an ' if pair[not ass[i]][0] in 'aeiou' else 'a ')+pair[not ass[i]] for i,n in enumerate(names))+'.'
  return {'prompt':p0,'answer':ans}

if __name__=='__main__':
 import json
 for i in range(3): print(json.dumps(item(i),indent=2))
"""

GEN_CD = r"""import argparse, json, random, time, os
import numpy as np

SUFFIX = '''\n\nFinal answer format instructions:
1. Provide your solution as a arithmetic expression (no '=' sign).
2. Do not include the target number in the expression.
3. Use '*' for multiplication.
4. Use '/' for division.
5. Do not include any other text or formatting.


Put only the final answer inside <answer></answer>.'''

def prompt_for(target, nums, kind=None):
    ns=', '.join(map(str,nums)); k=random.randrange(3) if kind is None else kind
    if k==0: s=f'Calculate {target} using all of these numbers: {ns}.\nYou can only use each number once.'
    elif k==1: s=f'Find a way to make {target} using all of these numbers: {ns}.\nEach number can only be used once.'
    else: s=f'Using all the numbers {ns}, create an expression that equals {target}.\nYou can only use each number once.'
    return s+SUFFIX

def atom(a, op, b):
    def fmt(x): return str(x[0]) if isinstance(x,tuple) else str(x)
    av,bv=(a[0],a[1]) if isinstance(a,tuple) else (a,a), (b[0],b[1]) if isinstance(b,tuple) else (b,b)
    # tuple is (value, expression); scalar leaves are both value and text
    if isinstance(a,tuple): av,at=a
    else: av=a; at=str(a)
    if isinstance(b,tuple): bv,bt=b
    else: bv=b; bt=str(b)
    if op=='+': v=av+bv; e=f'{at} + {bt}'
    elif op=='-':
        if av<=bv: return None
        v=av-bv; e=f'{at} - {bt}'
    elif op=='*':
        v=av*bv; e=f'{at}*{bt}'
    else:
        if bv==0 or av%bv: return None
        v=av//bv; e=f'{at}/{bt}'
    return (v,e)

def par(x):
    v,e=x
    if any(o in e for o in [' + ',' - ']): return (v,f'({e})')
    return x

def clean(e):
    # Parenthesize additive subexpressions only when required by precedence.
    return e

def make_example():
    # Match observed families while reserving some coverage for every binary tree/operator.
    r=random.random()
    if r<0.24: cat='linear_add'
    elif r<0.54: cat='mul_add'
    elif r<0.85: cat='nested_mul'
    elif r<0.94: cat='other'
    else: cat='division'
    for _ in range(1000):
        a,b,c=[random.randint(1,100) for _ in range(3)]
        try:
            if cat=='linear_add':
                op1=random.choice(['+','-']); op2=random.choice(['+','-'])
                x=atom(a,op1,b)
                if x is None: continue
                y=atom(x,op2,c)
            elif cat=='mul_add':
                if random.random()<.65:
                    y=atom(atom(a,'*',b),random.choice(['+','-']),c)
                else:
                    # a + b*c or a - b*c; multiplication naturally binds first
                    bc=atom(b,'*',c); y=atom(a,random.choice(['+','-']),bc) if bc else None
            elif cat=='nested_mul':
                bc=atom(b,random.choice(['+','-']),c)
                y=atom(a,'*',par(bc)) if bc else None
            elif cat=='other':
                shape=random.randrange(3)
                if shape==0: y=atom(atom(a,'*',b),'*',c)
                elif shape==1:
                    ab=atom(a,random.choice(['+','-']),b); y=atom(par(ab),'*',c) if ab else None
                else:
                    ab=atom(a,'*',b); y=atom(ab,'/',c) if ab else None
            else:
                # Exact divisions in either tree shape, sometimes followed by multiplication/addition.
                shape=random.randrange(4)
                if shape==0:
                    ab=atom(a,'/',b); y=atom(ab,'*',c) if ab else None
                elif shape==1:
                    ab=atom(a,'*',b); y=atom(ab,'/',c) if ab else None
                elif shape==2:
                    bc=atom(b,'/',c); y=atom(a,'*',bc) if bc else None
                else:
                    ab=atom(a,'/',b); y=atom(ab,random.choice(['+','-']),c) if ab else None
            if y is None: continue
            target,expr=y
            if not (1<=target<=3000): continue
            # Main observed distribution is 100..999; retain broader coverage 15% of the time.
            if not (100<=target<=999) and random.random()>.15: continue
            nums=[a,b,c]; random.shuffle(nums)
            return {'prompt':prompt_for(target,nums),'answer':expr,'category':cat}
        except (TypeError,ZeroDivisionError):
            continue
    raise RuntimeError('generation failed')

def generate(n,seed):
    random.seed(seed)
    data=[make_example() for _ in range(n)]
    with open('synthetic.jsonl','w') as f:
        for d in data: f.write(json.dumps(d)+'\n')
    print('generated',n,'examples', {k:sum(x['category']==k for x in data) for k in set(x['category'] for x in data)},flush=True)

"""
