"""One shared loader, per-input priors, prompt projection and retrospective scoring."""
import hashlib
import json
from pathlib import Path
import torch
from BAIGES.interpretability import ROOT
from BAIGES.interpretability import native as mac
from BAIGES.interpretability.grading import judged, sb

def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temporary.replace(path)


class Runtime:
    def __init__(self, task, device="cuda", checkpoint=None, temperature=1.0):
        self.task = task
        self.device = torch.device(device)
        self.temperature = temperature
        backbone, sampler = mac.import_law()
        if checkpoint is None:
            raise ValueError("An explicit checkpoint path is required")
        self.checkpoint = Path(checkpoint)
        self.checkpoint_hash = fingerprint(self.checkpoint)
        self.model = mac.Model(
            mac.read_checkpoint(self.checkpoint),
            backbone,
            model_config="small-loop" if task == "math" else "tiny-loop",
            num_tokens=512 if task == "math" else 180,
        )
        self.model.device = self.device
        self.model.backbone.to(self.device).eval().requires_grad_(False)
        self.model.prior_sample = lambda *shape: torch.randint(
            self.model.vocab_size, shape, device=self.device
        )
        self.net = self.model.backbone
        self.sampler = sampler(
            steps_policy="full",
            noise_removal="greedy",
            temperature_schedule=lambda _: self.temperature,
        )
        self.width = self.net.vocab_embed.matrix.shape[1]
        self.middle = len(self.net.blocks) // 2
        self.length = self.model.num_tokens
        self.eos = 0 if task == "math" else None
        if task == "math":
            tok = mac.tokenizer_path()
            self.tokenizer = mac.Tokenizer.from_file(str(tok))
            config = json.loads((tok.parent / "tokenizer_config.json").read_text())
            self.bos = self.tokenizer.token_to_id(config["bos_token"])
            self.eos = self.tokenizer.token_to_id(config["eos_token"])
            self.separator = mac.OmegaConf.load(
                mac.LAB / "configs/data/gsm8k-test.yaml"
            ).separator

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(self, row):
        if self.task == "sudoku":
            return [11, *row["grid"], 11]
        return [
            self.bos,
            *self.encode(row["question"].strip()),
            *self.encode(self.separator),
        ]

    def labels(self, row):
        return (
            row["target"]
            if self.task == "sudoku"
            else self.encode(row["reference"]) + [self.eos]
        )

    def initial(self, rows, steps, seed):
        lengths = torch.tensor(
            [len(self.prompt(row)) for row in rows], device=self.device
        )
        prefix = torch.zeros(
            len(rows), int(lengths.max()), dtype=torch.long, device=self.device
        )
        for i, row in enumerate(rows):
            tokens = self.prompt(row)
            prefix[i, : len(tokens)] = torch.tensor(tokens, device=self.device)
        # Every question gets its own prior, independent of batch size and resume boundaries.
        prior = []
        for row in rows:
            generator = torch.Generator().manual_seed(seed + row["source_index"])
            prior.append(
                torch.randint(
                    self.model.vocab_size, (self.length,), generator=generator
                )
            )
        self.model.prior_sample = lambda *shape: torch.stack(prior).to(self.device)
        state = self.sampler.init_state(
            self.model,
            len(rows),
            num_steps=steps,
            prefix_tokens=prefix,
            prefix_lengths=lengths,
        )
        return state, lengths

    def mask(self, ids, lengths, rows):
        positions = torch.arange(self.length, device=self.device)[None]
        mask = positions >= lengths[:, None]
        if self.task == "math":
            ends = (
                torch.where((ids == self.eos) & mask, positions, self.length)
                .min(-1)
                .values
            )
            return mask & (positions <= ends[:, None])
        for i, row in enumerate(rows):
            mask[i, lengths[i] :] = torch.tensor(
                [v == 0 for v in row["grid"]], device=self.device
            )
        return mask

    def evaluate(self, ids, row, prefix):
        values = ids[prefix:].tolist()
        if self.task == "sudoku":
            wrong = sum(a != b for a, b in zip(values, row["target"]))
            return dict(
                correct=wrong == 0, wrong_cells=wrong, answer=values, status="ok"
            )
        code = mac.decode(ids[prefix:], self.tokenizer)
        answer, status = judged(code)
        return dict(
            correct=bool(sb._numbers_equal(answer, row["gold"])),
            answer=answer,
            status=status,
            code=code,
        )


class Task(Runtime):
    def __init__(self, name, device, checkpoint, temperature):
        if name != "maze":
            super().__init__(name, device, checkpoint, temperature)
            return
        self.task, self.device, self.temperature = name, torch.device(device), temperature
        self.checkpoint = Path(checkpoint)
        self.checkpoint_hash = fingerprint(self.checkpoint)
        backbone, sampler = mac.import_law()
        self.model = mac.Model(mac.read_checkpoint(checkpoint), backbone,
                               model_config="maze-loop", num_tokens=800)
        self.model.device = self.device
        self.net = self.model.backbone.to(self.device).eval().requires_grad_(False)
        self.sampler = sampler(steps_policy="full", noise_removal="greedy",
                               temperature_schedule=lambda _: temperature)
        self.width = self.net.vocab_embed.matrix.shape[1]
        self.middle = len(self.net.blocks) // 2
        self.length, self.eos = self.model.num_tokens, None

    def prompt(self, row):
        return row["grid"] if self.task == "maze" else super().prompt(row)

    def evaluate(self, ids, row, prefix):
        if self.task == "maze":
            from BAIGES.interpretability.maze import metrics
            result = metrics(row["grid"], ids[None, prefix:].cpu(), row["distance"])
            return dict(correct=result["valid"], status="bfs_valid_shortest_path",
                        layout_matches=result["layout_matches"])
        if self.task == "sudoku":
            result = super().evaluate(ids, row, prefix)
            result.pop("answer")
            result["label_kind"] = "unique_solution"
            return result
        from BAIGES.interpretability.grading import judged, sb
        result = dict(code=mac.decode(ids[prefix:].cpu(), self.tokenizer),
                      label_kind="unverified_synthetic_reference_agreement")
        answer, status = judged(result["code"])
        gold, reference_status = judged(row["reference"])
        result.update(answer=answer, status=status, reference_status=reference_status,
                      reference_answer=gold,
                      correct=bool(status == "ok" and sb._numbers_equal(answer, gold))
                      if reference_status == "ok" else None)
        return result
