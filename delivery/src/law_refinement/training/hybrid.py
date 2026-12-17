"""75/25 mixture of standard denoising and Persistent States updates, with optional injection of clean and
wrong answer tokens into the carried state."""
import sys

import torch
import torch.nn.functional as F

from law_refinement.paths import LAB, SHIMS

# The lab's modules (algo, samplers, ...) are top-level modules of external/law, not a package.
sys.path[:0] = [folder for folder in (str(SHIMS), str(LAB)) if folder not in sys.path]

import algo  # noqa: E402
import samplers  # noqa: E402

OfficialLAW = algo.LAW


class HybridLAW(OfficialLAW):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.refinements = int(config.algo.persistent_steps)
        self.inject_carry = bool(config.algo.hybrid_inject)
        self.plan_steps = int(config.algo.hybrid_plan_steps)
        self.signature = {
            'steps': self.plan_steps,
            'refinements': self.refinements,
            'inject': self.inject_carry,
            'seed': int(config.seed),
        }
        count = round(self.plan_steps * 0.25)
        schedule = torch.arange(self.plan_steps) < count
        generator = torch.Generator().manual_seed(config.seed + 1)
        self.persistent_updates = schedule[torch.randperm(self.plan_steps, generator=generator)].tolist()
        if config.model.mode_embedding or self.refinements < 2:
            raise ValueError('Hybrid training needs no mode embedding and at least two passes per slot')
        self.maze = config.data.train == 'maze'
        if self.maze and self.inject_carry:
            self.maze_open_id = tokenizer.open_id
            self.maze_path_id = tokenizer.path_id
        self.pool = None

    def on_train_start(self):
        super().on_train_start()
        if self.trainer.accumulate_grad_batches != 1 or self.trainer.world_size != 1:
            raise ValueError('Persistent pool requires one GPU and no accumulation')
        if self.pool is not None:
            self.pool = {key: value.to(self.device) for key, value in self.pool.items()}

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['hybrid_signature'] = self.signature
        if self.pool is not None:
            checkpoint['persistent_pool'] = {
                key: value.detach().cpu().clone() for key, value in self.pool.items()}

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        self.pool = checkpoint.get('persistent_pool')
        saved = checkpoint.get('hybrid_signature')
        if saved is not None and saved != self.signature:
            raise ValueError(f'Hybrid resume configuration differs: {saved} vs {self.signature}')
        if saved is not None and self.pool is None and any(
                self.persistent_updates[:checkpoint['global_step']]):
            raise ValueError('Training resume requires the saved persistent pool')

    def _initialize_pool(self, tokens, mask):
        batch, length = tokens.shape
        # Shortened first trajectories stagger subsequent slot replacements.
        lifetimes = 1 + torch.arange(batch, device=tokens.device) % self.refinements
        self.pool = {
            'tokens': tokens.clone(),
            'mask': mask.clone(),
            'prior': self.q_xt(tokens, torch.zeros(batch, 1, device=tokens.device),
                               use_pure_noise=True, valid_tokens=mask),
            'carry': torch.zeros(batch, length, self.config.model.hidden_size,
                                 device=tokens.device),
            'age': torch.zeros(batch, dtype=torch.long, device=tokens.device),
            'lifetime': lifetimes,
            'inject_age': self._injection_ages(lifetimes),
            'num_wrong': torch.zeros((), device=tokens.device, dtype=torch.long),
            'num_correct': torch.zeros((), device=tokens.device, dtype=torch.long),
            'temperature': self._carry_temperatures(
                batch, 1, tokens.device, True)[0].detach(),
            'trajectories_started': torch.tensor(batch, device=tokens.device),
        }

    def _refresh_pool(self, tokens, mask):
        pool = self.pool
        replace = pool['age'] >= pool['lifetime']
        count = int(replace.sum())
        if count > len(tokens):
            raise ValueError('Incoming batch is too small to refill persistent slots')
        if count:
            pool['tokens'][replace] = tokens[:count]
            pool['mask'][replace] = mask[:count]
            pool['prior'][replace] = self.q_xt(
                tokens[:count], torch.zeros(count, 1, device=tokens.device),
                use_pure_noise=True, valid_tokens=mask[:count])
            pool['age'][replace] = 0
            pool['lifetime'][replace] = self.refinements
            pool['inject_age'][replace] = self._injection_ages(pool['lifetime'][replace])
            pool['temperature'][replace] = self._carry_temperatures(
                count, 1, tokens.device, True)[0].detach()
            pool['trajectories_started'] += count

    def _injection_ages(self, lifetimes):
        generator = torch.Generator(device=lifetimes.device)
        generator.manual_seed(self.config.seed + 20_000 + self.global_step)
        draw = torch.rand(lifetimes.shape, device=lifetimes.device, generator=generator)
        # Age zero enters from the prior, so no carry is available to edit then.
        return 1 + (draw * (lifetimes - 1)).long()

    @torch.no_grad()
    def _inject(self, carry, times):
        pool = self.pool
        tokens = pool['tokens']
        eligible = (pool['age'] == pool['inject_age'])[:, None] & pool['mask'].bool()
        generator = torch.Generator(device=tokens.device)
        generator.manual_seed(self.config.seed + 10_000 + self.global_step)
        draw = torch.rand(tokens.shape, device=tokens.device, generator=generator)
        if self.maze:
            eligible = eligible & ((tokens == self.maze_open_id) | (tokens == self.maze_path_id))
            wrong_probability = 0.05 + 0.05 * times[:, None]
            total_probability = 0.15
            wrong_tokens = self.maze_open_id + self.maze_path_id - tokens
        else:
            eligible = eligible & (tokens >= 1) & (tokens <= 9)
            wrong_probability = 0.10 + 0.10 * times[:, None]
            total_probability = 0.30
            offset = torch.randint(1, 9, tokens.shape, device=tokens.device, generator=generator)
            wrong_tokens = (tokens - 1 + offset) % 9 + 1
        wrong = eligible & (draw < wrong_probability)
        inject = eligible & (draw < total_probability)
        injected_tokens = torch.where(wrong, wrong_tokens, tokens)
        pool['num_wrong'] += wrong.sum()
        pool['num_correct'] += (inject & ~wrong).sum()
        return torch.where(inject[..., None],
                           self.backbone.vocab_embed(injected_tokens).to(carry.dtype), carry)

    def persistent_loss(self, input_tokens, valid_tokens):
        if self.pool is None:
            self._initialize_pool(input_tokens, valid_tokens)
        else:
            self._refresh_pool(input_tokens, valid_tokens)
        pool = self.pool
        times = 1 - pool['age'].float() / (self.refinements - 1)
        _, alpha = self.noise(times)
        sigma = self._process_sigma(self._sigma_from_alphat(alpha[:, None]))
        fresh = pool['age'] == 0
        embeddings = self.backbone.vocab_embed(pool['prior'])
        carry = torch.where(fresh[:, None, None], embeddings, pool['carry'])
        if self.inject_carry:
            carry = self._inject(carry, times)
        # Prompt embeddings follow the current parameters at every update.
        clean = F.embedding(pool['tokens'], self.backbone.vocab_embed.matrix)
        carry = torch.where(pool['mask'].bool()[:, :, None], carry, clean)
        with torch.amp.autocast('cuda', dtype=torch.float32, cache_enabled=False):
            log_p, next_context = self.backbone.forward_carry(
                pool['prior'], sigma,
                samplers.CarryContext(carry=carry, carry_representation='expected_embedding',
                                      injection_mode='replace', looped=True),
                carry_representation='expected_embedding', injection_mode='replace',
                x0=pool['tokens'], valid_tokens=pool['mask'],
                detach=True, prediction_grad=True, return_carry=True,
                carry_temperature=pool['temperature'])
            loss = -log_p.gather(-1, pool['tokens'].unsqueeze(-1)).squeeze(-1)
        masked_loss = loss * pool['mask']
        average = masked_loss.sum() / pool['mask'].sum()
        if not torch.isfinite(average):
            raise RuntimeError('Persistent loss is non-finite')
        self.log('persistent/ce', average.detach(), on_step=True, on_epoch=False)
        self.log('persistent/mean_age', pool['age'].float().mean(), on_step=True)
        self.log('persistent/new_fraction', fresh.float().mean(), on_step=True)
        self.log('persistent/trajectories_started', pool['trajectories_started'].float(),
                 on_step=True)
        pool['carry'] = next_context.carry.detach()
        pool['age'] += 1
        # Metrics count all supervised tokens in the retained batch.
        return masked_loss

    def training_step(self, batch, batch_idx):
        persistent = self.persistent_updates[self.global_step]
        self.log('hybrid/persistent', float(persistent), on_step=True, on_epoch=False)
        if not persistent:
            return super().training_step(batch, batch_idx)
        # The retained pool is batch 256 even when the incoming batch is partial.
        loss = self.persistent_loss(batch['input_ids'], batch['attention_mask'])
        count = self.pool['mask'].sum()
        value = loss.sum() / count
        self.metrics.update_train(loss.sum().detach(), 0.0, count)
        self.log('trainer/loss', value.detach(), on_step=True, on_epoch=False)
        self.log('hybrid/injected_wrong', self.pool['num_wrong'].float(), on_step=True)
        self.log('hybrid/injected_correct', self.pool['num_correct'].float(), on_step=True)
        return value
