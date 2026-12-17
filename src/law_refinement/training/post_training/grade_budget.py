"""Apply the released GSM8K grader after a conservative syntax check in a bounded worker."""
import ast
import collections
import json
from pathlib import Path
import resource
import sys

from law_refinement.paths import LAB

sys.path.insert(0,str(LAB))  # the lab's released GSM8K grader
import sandbox_gsm8k as lab
from .teacher import correct

ALLOWED = set("""Module FunctionDef arguments arg Name Load Store Constant Expr Assign AugAssign
BinOp UnaryOp Return Call Add Sub Mult Div FloorDiv Mod Pow USub UAdd For While If JoinedStr
FormattedValue Compare Lt Gt LtE GtE Eq NotEq List Tuple Import alias Attribute""".split())
FUNCTIONS = set('print int float abs len sum range min max round str bool enumerate'.split())


def vetted(code):
    try:
        tree = ast.parse(lab._extract_code(code))
    except (ValueError, SyntaxError, RecursionError):
        return False
    if len(code)>6000 or not tree.body:
        return False
    for n in ast.walk(tree):
        if type(n).__name__ not in ALLOWED:
            return False
        if isinstance(n,ast.Import) and any(a.name!='math' or a.asname for a in n.names):
            return False
        if isinstance(n,ast.Attribute) and not (isinstance(n.value,ast.Name) and
                n.value.id=='math' and n.attr in {'sqrt','tan','ceil','floor','pi'}):
            return False
        if isinstance(n,ast.FunctionDef) and (n.decorator_list or n.name.startswith('_')):
            return False
        if isinstance(n,ast.Name) and n.id.startswith('_'):
            return False
        if isinstance(n,ast.Call) and not (isinstance(n.func,ast.Name) and n.func.id in FUNCTIONS
                or isinstance(n.func,ast.Attribute)):
            return False
    return True


def grade(code, cache):
    if code in cache:
        return cache[code]
    if not vetted(code):
        return None, 'syntax_or_filter'
    try:
        with lab._time_limit(0.1):
            ns=lab._safe_exec_no_timer(lab._extract_code(code))
            fn=ns['simple_math_problem']
            with lab.contextlib.redirect_stdout(lab.io.StringIO()) as buf:
                value=lab._to_number(fn())
            if value is None:
                value=lab._extract_text_answer(buf.getvalue())
            if value is not None:
                value=float(value)
    except Exception:
        value=None
    cache[code]=value,'evaluated'
    return cache[code]


def audit(home, root):
    data=root/'data'
    raw=Path(json.loads((data/'manifest.json').read_text())['derived_from'])
    for split,folder,src in [('confirm','heldout-14v1',data),('test','heldout-14v2',raw)]:
        gold=[json.loads(x)['answer'] for x in (src/f'gsm8k_{split}.jsonl').read_text().splitlines()]
        for path in sorted((home/folder).glob(f'{split}-*.jsonl')):
            arm=path.stem.split('-')[-1]
            for line in path.open():
                r=json.loads(line)
                i=r['index']
                code=r['code']
                ok=vetted(code) and bool(lab.evaluate_samples(code,gold[i],timeout_s=0.1))
                print(split,arm,i,int(r['correct']),int(ok),int(vetted(code)),sep=',')


def export(root,arm,stage):
    cache={}
    for f in sorted((root/'budget14v3').glob(arm+'-*.jsonl')):
        for line in f.open():
            r=json.loads(line)
            if (r['i']<997) != (stage=='fit'):
                continue
            for k,a in enumerate(r['attempts']):
                val,status=grade(a['code'],cache)
                print(json.dumps([r['i'],r['key'],k,val,int(correct(val,r['gold'])),
                                  int(correct(a['value'],r['gold'])),status,*a['features']],allow_nan=False))


def fallback(home, root):
    for arm in ('base','10'):
        for kind in ('replicate','test'):
            cache={}
            if kind=='test':
                files=(home/'heldout-14v2').glob(f'test-*-{arm}.jsonl')
                orig={r['index']:r for path in files for r in map(json.loads,path.open())}
            else:
                files=(root/'budget14v3').glob(arm+'-*.jsonl')
                orig={r['i']:r['attempts'][0] for path in files
                      for r in map(json.loads,path.open()) if r['i']>=997}
            trace=root/'budget14v3'/f'replay-{arm}-{kind}.jsonl'
            replay={r['i']:r for r in map(json.loads,trace.open())}
            for i,a in orig.items():
                value,_=grade(a['code'],cache)
                if value is not None:
                    continue
                r=replay[i]
                step=0
                if r['same']:
                    for t,c in r['history'][1:]:
                        value,_=grade(c,cache)
                        if value is not None:
                            step=t
                            break
                print(kind,arm,i,int(r['same']),step,int(correct(value,r['gold'])),sep=',')


if __name__=='__main__':
    # Keep resource ceilings independent of the GPU runtime.
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    home,root=map(Path,sys.argv[1:3])
    if sys.argv[3]=='audit':
        audit(home,root)
    elif sys.argv[3]=='fallback':
        fallback(home,root)
    else:
        export(root,*sys.argv[3:])
