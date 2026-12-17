# GSM8K teacher pilots

**Question.** Before the GSM8K program-correction post-training (`law_refinement.training.post_training.maths`), which editor prompt should the OpenAI teacher use to repair wrong drafts, at what reasoning effort, and at what cost? The pilots run the teacher on a fixed cohort of 200 drafts of GSM8K training problems; no model is trained.

**Outcome.** `results/luna_costs.csv` compares the cost per editor mode from the logged API usage; `results/luna_minimal.csv` compares the accepted repairs of the original and minimal editors under the training filters. The training command offers the editors compared here (`--editor original`, `minimal`, `all`). The report does not use these numbers.

| Script | What it does | API calls |
|---|---|---|
| `pilot_drafts.py` | Samples the fixed cohort of drafts from a checkpoint (GPU) | no |
| `pilot_luna.py` | Sends the drafts to the teacher, journals replies, reuses completed ones | **yes** (`OPENAI_API_KEY`) |
| `pilot_minimal.py` | Replays the saved replies offline through the training filters → `luna_minimal.csv` | no |
| `pilot_costs.py` | Costs per editor mode from the logged usage → `luna_costs.csv` | no |
| `pilot_review.py` | Prints accepted and rejected repairs of one run for review | no |

Rerun: the pilots' run folders (drafts, tokenizer, teacher journals) are private and not shipped; put them under `outputs/gsm8k_teacher_pilots/runs/` (`luna-pilot`, `luna-pilot-<mode>`, `luna-pilot-medium`, `luna-pilot-medium-minimal`), then run e.g. `python other_experiments/gsm8k_teacher_pilots/pilot_minimal.py`; the tables are written to `outputs/gsm8k_teacher_pilots/`. The scripts import the teacher and revision code from `law_refinement.training.post_training`.
