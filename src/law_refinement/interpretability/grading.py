"""Published-study arithmetic grading, preserving supported-program statuses."""
import ast
import contextlib
import io
import sys
from law_refinement.interpretability.native import LAB
sys.dont_write_bytecode = True
sys.path.insert(0, str(LAB))
import sandbox_gsm8k as sb

def run_program(response, timeout_s):
  """The steps of sb.evaluate_samples, returning the program's value instead of a bool."""
  code = sb._extract_code(response)
  stdout = io.StringIO()
  try:
    with sb._time_limit(timeout_s):
      ns = sb._safe_exec_no_timer(code)
      fn = ns.get('simple_math_problem', None)
      if fn is None:
        return None, 'no_function'
      with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
        out = fn()
  except sb._Timeout:
    return None, 'timeout'
  except Exception as err:  # noqa: BLE001, the sandbox treats every exception as wrong
    return None, f'error:{type(err).__name__}'
  value = sb._to_number(out)
  if value is None:
    value = sb._extract_text_answer(stdout.getvalue())
  return value, ('ok' if value is not None else 'no_answer')



SAFE_NODES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.Name, ast.Load, ast.Store, ast.Assign,
    ast.AugAssign, ast.Return, ast.Expr, ast.Constant, ast.BinOp, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.UnaryOp, ast.USub, ast.UAdd,
    ast.Call, ast.For, ast.Tuple, ast.List, ast.If, ast.Compare, ast.Eq, ast.NotEq,
    ast.Lt, ast.Gt, ast.LtE, ast.GtE,
}
SAFE_CALLS = {"abs", "min", "max", "sum", "int", "float", "round", "len", "range"}


def score(text):
    code = sb._extract_code(text)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None, "syntax"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, "no_function"
    func = tree.body[0]
    if func.name != "simple_math_problem" or func.decorator_list or func.args.args:
        return None, "unsupported"
    for node in ast.walk(tree):
        if type(node) not in SAFE_NODES:
            return None, "unsupported"
        if isinstance(node, ast.FunctionDef) and node is not func:
            return None, "unsupported"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_CALLS:
                return None, "unsupported"
        if isinstance(node, ast.For):
            if not isinstance(node.iter, ast.Call) or not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range":
                return None, "unsupported"
            if any(not isinstance(a, ast.Constant) or type(a.value) != int or abs(a.value) > 1000
                   for a in node.iter.args):
                return None, "unsupported"
    with sb._time_limit(0.15):
        try:
            answer = sb._to_number(sb._safe_exec_no_timer(code)["simple_math_problem"]())
        except (ArithmeticError, LookupError, NameError, TypeError, ValueError, sb._Timeout) as error:
            return None, type(error).__name__
    return answer, "ok" if answer is not None else "no_answer"



NODES = set("""Module FunctionDef arguments Name Load Store Assign AugAssign Return Expr Constant
    BinOp Add Sub Mult Div FloorDiv Mod Pow UnaryOp USub UAdd List Tuple Call JoinedStr
    FormattedValue""".split())
CALLS = {"print", "round", "int", "float", "len", "min", "max", "sum"}


def observed(out):
    if out["status"] != "unsupported":
        return out["answer"], out["status"]
    code = sb._extract_code(out["code"])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, "syntax"
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return out["answer"], out["status"]
    function = tree.body[0]
    if function.name != "simple_math_problem" or function.decorator_list or function.args.args:
        return out["answer"], out["status"]
    for node in ast.walk(tree):
        if type(node).__name__ not in NODES or isinstance(node, ast.FunctionDef) and node is not function:
            return out["answer"], out["status"]
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.func.id not in CALLS):
            return out["answer"], out["status"]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or type(node.right.value) != int or abs(node.right.value) > 8:
                return out["answer"], out["status"]
        if isinstance(node, ast.FormattedValue) and (node.format_spec is not None or node.conversion != -1):
            return out["answer"], out["status"]
    return run_program(code, .25)



def judged(code):
    answer, status = score(code)
    return observed(dict(code=code, answer=answer, status=status))
