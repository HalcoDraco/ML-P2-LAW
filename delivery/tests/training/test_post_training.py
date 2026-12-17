"""CPU-only checks of law_refinement.training.post_training. No checkpoints, API credentials, data downloads or optimization."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import torch
from torch.nn import functional as F

from law_refinement.training.post_training.maze_paths import path_loss
from law_refinement.training.post_training.revisions import Question, generate, questions, revision_loss, targets, token_edits, replace_draft
from law_refinement.training.post_training.maths import revision_schedule
import random
from law_refinement.training.post_training.teacher import Teacher, number, MINIMAL
from law_refinement.training.post_training import maze


class PathTests(unittest.TestCase):
    def test_brute_force(self):
        # Six shortest paths, one forced path and an adjacent goal in one batch.
        boards = torch.tensor(
            [[3, 2, 2, 2, 2, 2, 2, 2, 4], [3, 2, 2, 1, 1, 2, 2, 2, 4], [3, 4, 2, 2, 2, 2, 2, 2, 2]]
        )
        routes = [[(1, 2, 5), (1, 4, 5), (1, 4, 7), (3, 4, 5), (3, 4, 7), (3, 6, 7)], [(1, 2, 5)], [()]]
        tokens = boards.repeat(1, 2)
        mask = torch.zeros_like(tokens)
        mask[:, 9:] = 1
        logits = torch.randn(3, 18, 6, generator=torch.Generator().manual_seed(4), requires_grad=True)
        p = logits.log_softmax(-1)
        nearest = path_loss(p, tokens, mask, "nearest")
        semantic = path_loss(p, tokens, mask, "semantic")
        direct = []
        for b, paths in enumerate(routes):
            targets = boards[b].repeat(len(paths), 1)
            for i, path in enumerate(paths):
                targets[i, list(path)] = 5
            costs = -p[b, 9:].expand(len(paths), 9, 6).gather(-1, targets[..., None]).squeeze(-1)
            direct.append(-torch.logsumexp(-costs.sum(1), 0))
            edits = (targets != p[b, 9:].argmax(-1)).sum(1)
            self.assertTrue(any(torch.equal(nearest[b, 9:], v) for v in costs[edits == edits.min()]))
        expected = torch.stack(direct)
        torch.testing.assert_close(semantic.sum(1), expected)
        self.assertEqual(semantic[:, :9].count_nonzero(), 0)
        grads = [torch.autograd.grad(x.sum(), logits, retain_graph=True)[0] for x in (semantic, expected)]
        torch.testing.assert_close(*grads, atol=2e-6, rtol=1e-5)

    def test_preserve_valid_alternative(self):
        grid = torch.tensor([[3, 2, 2, 4]])
        answer = torch.tensor([[3, 2, 5, 4]])
        tokens = torch.cat([grid, torch.tensor([[3, 5, 2, 4]])], 1)
        logits = 20.0 * F.one_hot(torch.cat([grid, answer], 1), 6)
        mask = torch.tensor([[0] * 4 + [1] * 4])
        for variant in ("semantic", "nearest"):
            self.assertLess(abs(path_loss(logits.log_softmax(-1), tokens, mask, variant).sum()), 1e-5)

    def test_mixture(self):
        class Base:
            def __init__(self, *args):
                pass

            def _pass_loss(self, *args):
                return "original"

        cfg = NS(trainer=NS(max_steps=60276), seed=1)
        obj = maze.model_type(Base, "semantic", 0.25)(cfg, None)
        self.assertEqual(obj._mixed_updates.count(2), 15069)
        obj._mixed_update = 1
        self.assertEqual(obj._pass_loss(*([None] * 6)), "original")
        obj = maze.model_type(Base, "reference", 0.25)(cfg, None)
        obj._mixed_update = 2
        self.assertEqual(obj._pass_loss(*([None] * 6)), "original")

    def test_sequential_recipes_and_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "start.ckpt"
            ckpt.touch()
            args = NS(
                output=root,
                checkpoint=ckpt,
                cache=root,
                variants=maze.VARIANTS,
                seed=1,
                workers=1,
                steps=20,
                warmup=2,
                lr=3e-4,
                batch=8,
                microbatch=4,
                on_policy=0.25,
                save_every=10,
                eval_batch=8,
                eval_steps=[4, 16],
                dry_run=False,
                resume=False,
            )

            def fake_worker(command, **kwargs):
                folder, variant = Path(command[-2]), command[-1]
                cfg = maze.yaml.safe_load((folder / "recipe.yaml").read_text())
                if variant == "eval":
                    self.assertTrue(Path(cfg["eval"]["checkpoint_path"]).is_file())
                    self.assertEqual(folder.name, f"eval-{cfg['sampler']['steps']}")
                    (folder / "results.json").write_text(
                        json.dumps(dict(num_total=2, valid_solution_accuracy=1, accuracy=0.5))
                    )
                else:
                    self.assertEqual(cfg["training"]["finetune_path"], str(ckpt.resolve()))
                    (folder / "checkpoints").mkdir()
                    (folder / "checkpoints/0-20.ckpt").touch()

            with patch.object(maze.subprocess, "run", side_effect=fake_worker) as worker:
                maze.run(args)
                self.assertEqual(worker.call_count, 9)
                args.resume = True
                maze.run(args)
                self.assertEqual(worker.call_count, 9)
                args.lr *= 2
                with self.assertRaises(ValueError):
                    maze.run(args)


GOOD = "def simple_math_problem() -> int:\n    x = 5\n    return x + 2"
BAD = GOOD.replace("+", "-")


class TeacherTests(unittest.TestCase):
    def test_restricted(self):
        self.assertEqual(number(GOOD, repair=True), 7)
        for expr in ["7", "x", "abs(7)", '__import__("os")', "x / 0", "x ** 9999"]:
            self.assertIsNone(number(GOOD.replace("x + 2", expr), repair=True))
        self.assertIsNone(number(GOOD + '\nprint("ignored?")'))

    def test_budget_and_resume(self):
        with TemporaryDirectory() as temp, patch.dict("sys.modules", openai=MagicMock()) as modules:
            client = modules["openai"].OpenAI.return_value
            client.responses.create.return_value = NS(status="completed", output_text=GOOD, usage=None)
            a = NS(
                timeout=3,
                retries=0,
                model="fake",
                effort="minimal",
                max_calls=1,
                max_output_tokens=200,
                concurrency=2,
            )
            for _ in range(2):
                teacher = Teacher(Path(temp), a)
                self.assertEqual(teacher.repair([("q", BAD)]), [GOOD])
            with self.assertRaises(RuntimeError):
                teacher.repair([("q2", BAD)])
            self.assertEqual(client.responses.create.call_count, 1)
            self.assertEqual(
                set(json.loads(client.responses.create.call_args.kwargs["input"])), {"question", "draft"}
            )

    def test_minimal_request(self):
        with TemporaryDirectory() as temp, patch.dict("sys.modules", openai=MagicMock()) as modules:
            client = modules["openai"].OpenAI.return_value
            client.responses.create.return_value = NS(
                status="completed", output_text="x = 5\nreturn x + 2", usage=None)
            a = NS(timeout=3, retries=2, model="fake", effort="medium", editor="minimal",
                   max_calls=2, max_output_tokens=3072, concurrency=1)
            draft = BAD.replace("    x", '    """Question"""\n    x')
            q = ("q", draft, "5 + 2 = 7 #### 7")
            teacher = Teacher(Path(temp), a)
            self.assertEqual(teacher.repair([q]), [draft.replace("x - 2", "x + 2")])
            args = client.responses.create.call_args.kwargs
            self.assertEqual(args["instructions"], MINIMAL)
            self.assertEqual(json.loads(args["input"]), dict(
                question="q", reference=q[2], original_body="x = 5\nreturn x - 2"))
            self.assertEqual(args["reasoning"]["effort"], "medium")
            client.responses.create.return_value.output_text = "CONFLICT"
            self.assertEqual(teacher.repair([("other", draft, q[2])]), [""])
            self.assertEqual(client.responses.create.call_count, 2)

    def test_spacing(self):
        from law_refinement.training.post_training.revisions import format_repair, position_changes
        class Chars:
            def encode(self, text, **kwargs):
                return NS(ids=list(map(ord, text)))
            def decode(self, ids, **kwargs):
                return "".join(map(chr, ids))
        draft = BAD.replace("    return", "    \n    return")
        raw = GOOD.replace("    return", "\n    return")
        repaired = format_repair(draft, raw, Chars(), 5, 0, 1)
        self.assertEqual(repaired, draft.replace("x - 2", "x + 2"))
        self.assertEqual(number(repaired), 7)
        self.assertEqual(position_changes(draft, repaired), 1)
        self.assertEqual(format_repair(draft, raw, Chars(), 500, 0, 1), raw)

    def test_split(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "train"
            rows = [dict(question=q, answer="work #### 7") for q in ["q1", "Q1 ", "q2", "q3"]]
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            train, dev = questions(data, FakeTokenizer(), dict(separator="sep", bos=0, length=512), 1)
            self.assertEqual(len(train), 2)
            self.assertNotIn(dev[0], train)


@dataclass
class State:
    xt: torch.Tensor
    valid_tokens: torch.Tensor
    detach: bool
    reg: None
    carry: torch.Tensor = None


class FakeTokenizer:
    def decode(self, ids, **kw):
        return {1: BAD, 2: GOOD}.get(ids[0], "incomplete")

    def encode(self, code, **kw):
        return NS(ids=[1 if code == BAD else 2, 2])

    def token_to_id(self, name):
        return 5


class FakeNet:
    vocab_embed = NS(matrix=torch.zeros(6, 1))

    def forward_law(self, state, t, *, prediction_grad, return_carry, **kwargs):
        if prediction_grad:
            self.inputs = state, t
            self.logits = torch.zeros(len(t), 512, 6, requires_grad=True)
            return self.logits.log_softmax(-1), None
        i = 1 if state.carry is None else int(state.carry[0, 0, 0]) + 1
        state.carry = torch.full((len(t), 512, 1), float(i))
        ids = torch.tensor([1, 2 if i >= 3 else 0, 0])[:, None].expand(3, 512)
        return F.one_hot(ids, 6).float(), state


class RevisionTests(unittest.TestCase):
    def test_preselected_pass_keeps_invalid_state(self):
        rows = [Question("q" + str(i), [3] * (i+1), 7, "5+2 #### 7") for i in range(3)]
        net, tok = FakeNet(), FakeTokenizer()
        grid = torch.linspace(1, 1e-5, 9)
        drafts = generate(net, rows, tok, State, grid, None, 1., 9, all_states=True)
        rng = random.Random(9)
        expected = [rng.randrange(4, 8) for _ in rows]
        self.assertEqual([d.step for d in drafts], expected)
        self.assertEqual([d.carry[0, 0].item() for d in drafts], expected)
        self.assertIsNone(drafts[2].value)
        drafts[2].code = "def simple_math_problem():\n    x = 5\n    return x +"
        with TemporaryDirectory() as temp, patch.dict("sys.modules", openai=MagicMock()) as modules:
            client = modules["openai"].OpenAI.return_value
            client.responses.create.side_effect = [
                NS(status="completed", output_text="x = 5\nreturn x + 2", usage=None),
                NS(status="completed", output_text=GOOD, usage=None),
            ]
            teacher = Teacher(Path(temp), NS(editor="all", timeout=3, retries=0, model="fake",
                              effort="medium", max_calls=2, max_output_tokens=200, concurrency=1))
            items, stats = targets(drafts, tok, teacher, 0, .5, all_states=True)
            self.assertEqual((stats["preserved"], stats["repaired"], stats["nonnumeric_repaired"]), (1, 2, 1))
            self.assertEqual(stats["nonnumeric_reasons"], {"syntax": 1})
            sent = json.loads(client.responses.create.call_args.kwargs["input"])
            self.assertEqual(sent["draft"], drafts[2].code)
            self.assertEqual(sent["reference"], rows[2].reference)
            revision_loss(net, State, grid, items).backward()
            self.assertEqual(net.inputs[0].carry[-1, 0, 0].item(), expected[2])
        teacher = MagicMock()
        for response in [BAD, "", GOOD.replace("x + 2", "7 + 0")]:
            teacher.repair.return_value = [response]
            items, stats = targets(drafts[2:], tok, teacher, 0, .5, all_states=True)
            self.assertFalse(items)

    def test_schedule_and_log_tail(self):
        previous = {}
        for rate, total, long in [(0.02,20,5), (0.10,100,25), (0.25,250,62)]:
            plan = revision_schedule(NS(steps=1000, seed=433, long_rate=.25,
                                        nfe=[32,64], on_policy=rate))
            self.assertEqual(len(plan), total)
            self.assertEqual(list(plan.values()).count(64), long)
            self.assertLessEqual(previous.items(), plan.items())
            previous = plan
        rng = random.Random(433)
        counts = [0] * 5
        for _ in range(20000):
            mode = rng.random()
            rank = max(k for k in range(1,5) if replace_draft(k, mode, rng))
            counts[rank] += 1
        for count, expected in zip(counts[1:], [.1,.5,.2253,.1747]):
            self.assertAlmostEqual(count / 20000, expected, delta=.012)

    def test_sample_matches_carry(self):
        rows = [Question("q" + str(i), [3] * (i+1), 7) for i in range(3)]
        grid = torch.linspace(1, 1e-5, 5)
        drafts = generate(FakeNet(), rows, FakeTokenizer(), State, grid, None, 1., 9)
        self.assertEqual([d.step for d in drafts], [2,3,3])
        self.assertEqual([d.rank for d in drafts], [2,1,0])
        self.assertEqual([d.carry[0,0].item() for d in drafts[:2]], [2,3])
        self.assertIsNone(drafts[2].carry)
        self.assertEqual(token_edits([1,2,3,4],[1,5,7,3,4]),2)

    def test_first_numeric_and_supervised_next_pass(self):
        rows = [Question("q" + str(i), [3] * (i + 1), 7) for i in range(3)]
        net, tok = FakeNet(), FakeTokenizer()
        grid = torch.linspace(1, 1e-5, 5)
        drafts = generate(net, rows, tok, State, grid, [2, 3], 1.0, 9)
        self.assertEqual([(d.step, d.value) for d in drafts], [(2, 3), (3, 7), (3, None)])
        teacher = MagicMock()
        teacher.repair.return_value = [GOOD]
        items, stats = targets(drafts, tok, teacher, 0, 0.5)
        teacher.repair.assert_called_once_with([("q0", BAD)])
        self.assertEqual((stats["preserved"], stats["repaired"], stats["rejected"]), (1, 1, 1))
        loss = revision_loss(net, State, grid, items)
        loss.backward()
        state, t = net.inputs
        self.assertEqual(state.carry[:, 0, 0].tolist(), [3, 2])
        torch.testing.assert_close(t, -(1 - 0.999 * grid[[3, 2]]).log())
        for i, (d, ids) in enumerate(items):
            positions = net.logits.grad[i].abs().sum(-1).nonzero().flatten().tolist()
            j = len(d.question.prefix)
            self.assertEqual(positions, list(range(j, j + len(ids))))
            self.assertEqual(ids[-1], 0)
        teacher.repair.return_value = [BAD]
        self.assertEqual(len(targets(drafts, tok, teacher, 0, 0.5)[0]), 1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
