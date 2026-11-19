"""Score one GSM8K response with the lab's sandbox (github/law/sandbox_gsm8k.py), in its own process.

record_trajectories.py starts one of these per distinct response, with a hard wall-clock
limit. The sandbox's own 5 s limit (SIGALRM) cannot interrupt a program that is stuck
inside a single C call (for example `10**10**10`), and intermediate-step decodes are far
more likely to contain such programs than final answers.

stdin:  {"response": str, "ground_truth": str, "timeout": float}
stdout: {"correct": bool, "answer": number | null, "gold": number | null,
         "status": str, "consistent": bool}
  correct     sandbox_gsm8k.evaluate_samples(response, ground_truth, timeout): exactly what
              the lab's GSM8K evaluation counts as correct.
  answer      the value the program returns, normalized as the sandbox does (or the last
              number it prints), so later analyses can compare answers across steps.
  status      ok | no_function | no_answer | timeout | error:<ExceptionType>
  consistent  whether `answer` reproduces `correct` (it always should; a check on this file).
"""
import contextlib
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into github/law
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'github' / 'law'))
import sandbox_gsm8k as sb  # noqa: E402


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


def main():
  request = json.load(sys.stdin)
  response, ground_truth = request['response'], request['ground_truth']
  timeout_s = float(request['timeout'])
  gold = sb._extract_gold_answer(ground_truth)
  try:
    value, status = run_program(response, timeout_s)
  except Exception as err:  # noqa: BLE001
    value, status = None, f'error:{type(err).__name__}'
  try:
    correct = bool(sb.evaluate_samples(response, ground_truth, timeout_s=timeout_s))
  except Exception:  # noqa: BLE001, evaluate_samples can raise after its try block
    correct = False
  json.dump({'correct': correct, 'answer': value, 'gold': gold, 'status': status,
             'consistent': correct == sb._numbers_equal(value, gold)}, sys.stdout)


if __name__ == '__main__':
  main()
