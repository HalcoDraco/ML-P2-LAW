"""Persistent States training: a pool of trajectories whose carried state survives between updates, with one
weight update after every pass."""
import math
import sys

import torch
import torch.nn.functional as F

from law_refinement.paths import LAB, SHIMS

# The lab's modules (algo, samplers, ...) are top-level modules of external/law, not a package.
sys.path[:0] = [folder for folder in (str(SHIMS), str(LAB)) if folder not in sys.path]

import algo  # noqa: E402
import samplers  # noqa: E402


class PersistentLAW(algo.LAW):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.refinements = int(config.algo.persistent_steps)
        self.scale_time_to_lifetime = config.algo.get('persistent_scale_time_to_lifetime', False)
        if self.refinements not in (8, 16, 32):
            raise ValueError('Supported trajectory lengths are 8, 16 and 32')
        if config.algo.loss != 'ce' or config.model.mode_embedding:
            raise ValueError('Persistent training requires CE and no mode embedding')
        probabilities = config.algo.get('persistent_lifetime_probabilities')
        weights = None
        if probabilities is not None:
            weights = torch.tensor(list(probabilities), dtype=torch.float64)
            if (weights.shape != (self.refinements,) or (weights < 0).any()
                    or not math.isclose(weights.sum().item(), 1.0)):
                raise ValueError('Provide one non-negative lifetime probability per refinement, summing to 1')
        self.register_buffer('_lifetime_weights', weights, persistent=False)
        self.pool = None

    def on_train_start(self):
        super().on_train_start()
        if self.trainer.accumulate_grad_batches != 1 or self.trainer.world_size != 1:
            raise ValueError('Persistent pool requires one GPU and no accumulation')
        if self.pool is not None:
            self.pool = {key: value.to(self.device) for key, value in self.pool.items()}

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        if self.pool is not None:
            checkpoint['persistent_pool'] = {
                key: value.detach().cpu().clone() for key, value in self.pool.items()}

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        self.pool = checkpoint.get('persistent_pool')
        if self.pool is None and self.config.mode == 'train':
            raise ValueError('Training resume requires a checkpoint with persistent states')

    def _initialize_pool(self, tokens, mask):
        batch, length = tokens.shape
        if self._lifetime_weights is None:
            # First-cycle prefixes establish staggered replacement phases.
            lifetimes = 1 + torch.arange(batch, device=tokens.device) % self.refinements
        else:
            lifetimes = torch.multinomial(self._lifetime_weights, batch, replacement=True) + 1
        self.pool = {
            'tokens': tokens.clone(),
            'mask': mask.clone(),
            'prior': self.q_xt(tokens, torch.zeros(batch, 1, device=tokens.device),
                               use_pure_noise=True, valid_tokens=mask),
            'carry': torch.zeros(batch, length, self.config.model.hidden_size,
                                 device=tokens.device),
            'age': torch.zeros(batch, dtype=torch.long, device=tokens.device),
            'lifetime': lifetimes,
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
            if self._lifetime_weights is None:
                pool['lifetime'][replace] = self.refinements
            else:
                pool['lifetime'][replace] = torch.multinomial(
                    self._lifetime_weights, count, replacement=True) + 1
            pool['temperature'][replace] = self._carry_temperatures(
                count, 1, tokens.device, True)[0].detach()
            pool['trajectories_started'] += count

    def _pool_times(self, age, lifetime):
        intervals = (lifetime - 1).clamp_min(1) if self.scale_time_to_lifetime else self.refinements - 1
        return 1 - age.float() / intervals

    def nll(self, input_tokens, output_tokens, context,
            current_accumulation_step=None, train_mode=False, valid_tokens=None):
        if not train_mode:
            return super().nll(input_tokens, output_tokens, context,
                               current_accumulation_step, train_mode, valid_tokens)
        if self.pool is None:
            self._initialize_pool(input_tokens, valid_tokens)
        else:
            self._refresh_pool(input_tokens, valid_tokens)
        pool = self.pool
        times = self._pool_times(pool['age'], pool['lifetime'])
        _, alpha = self.noise(times)
        sigma = self._process_sigma(self._sigma_from_alphat(alpha[:, None]))
        fresh = pool['age'] == 0
        embeddings = self.backbone.vocab_embed(pool['prior'])
        carry = torch.where(fresh[:, None, None], embeddings, pool['carry'])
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
            raise RuntimeError('Persistent Sudoku loss is non-finite')
        self.log('persistent/ce', average.detach(), on_step=True, on_epoch=False)
        self.log('persistent/mean_age', pool['age'].float().mean(), on_step=True)
        self.log('persistent/new_fraction', fresh.float().mean(), on_step=True)
        self.log('persistent/trajectories_started', pool['trajectories_started'].float(),
                 on_step=True)
        for age in range(self.refinements):
            selected = pool['age'] == age
            if selected.any():
                value = masked_loss[selected].sum() / pool['mask'][selected].sum()
                self.log(f'persistent/ce_pass_{age + 1}', value.detach(), on_step=True)
        pool['carry'] = next_context.carry.detach()
        pool['age'] += 1
        # Metrics count all supervised tokens in the retained batch.
        return masked_loss, times

    def training_step(self, batch, batch_idx):
        # The retained pool is batch 256 even when the incoming batch is partial.
        loss, _ = self.nll(batch['input_ids'], None, None, train_mode=True,
                           valid_tokens=batch['attention_mask'])
        value = loss.sum() / self.pool['mask'].sum()
        self.metrics.update_train(loss.sum().detach(), 0.0, self.pool['mask'].sum())
        self.log('trainer/loss', value.detach(), on_step=True, on_epoch=False)
        return value
