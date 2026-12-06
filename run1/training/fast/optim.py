"""FP32-master AdamW for bf16 trainables, with fused multi-tensor kernels.

Same law as training.sft.DisposableAdamW / lean_sft.LeanAdamW: masters are FP32
copies, each step casts the accumulated bf16 gradients to FP32, runs AdamW on
the masters with constant hyperparameters and copies the masters back into the
bf16 parameters. Only the kernel backend differs (fused instead of a Python
loop over ~600 tensors), which changes nothing but reduction rounding.

Opt-in, off by default (plan of record 2026-11-24.56, sft.lr_schedule_clip):
step(max_norm=...) clips the FP32 gradient copies to a total norm, with the
same law as torch.nn.utils.clip_grad_norm_ (one norm over every parameter of
every group); set_lr_scale(s) multiplies every group's learning rate by s.
A step with neither is bit-identical to the constant-rate, unclipped law.
"""
from __future__ import annotations

import torch


class MasterAdamW:
    """parameters: a flat iterable (one learning rate), or groups=[(params, lr), ...]."""

    def __init__(self, parameters=None, *, groups=None, lr=1e-4, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, fused=True):
        if (parameters is None) == (groups is None):
            raise ValueError('pass parameters or groups, not both')
        groups = [(list(parameters), lr)] if groups is None else [(list(g), group_lr) for g, group_lr in groups]
        self.parameters = [p for g, _ in groups for p in g]
        if not self.parameters or len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError('nonempty unique parameters required')
        masters = {id(p): torch.nn.Parameter(p.detach().float().clone()) for p in self.parameters}
        self.masters = [masters[id(p)] for p in self.parameters]
        self.optimizer = torch.optim.AdamW([{'params': [masters[id(p)] for p in g], 'lr': group_lr}
                                            for g, group_lr in groups], lr=lr, betas=tuple(betas), eps=eps,
                                           weight_decay=weight_decay, fused=fused,
                                           foreach=None if fused else True)
        self.base_lrs = [group_lr for _, group_lr in groups]
        self.last_grad_norm = None
        self.steps = 0
        self.moment_floor = None        # EXPERIMENTAL: (masters, floor), see floor_second_moments

    def floor_second_moments(self, parameters, floor):
        """EXPERIMENTAL (stress test): from now on, before every step, the second-moment estimate
        of each of ``parameters`` (a subset of this optimizer's) is raised elementwise to at least
        ``floor``. A weight whose gradient was rare during SFT then cannot take a larger Adam step
        than a weight whose second moment sits at the floor."""
        wanted = {id(p) for p in parameters}
        masters = [m for p, m in zip(self.parameters, self.masters) if id(p) in wanted]
        if len(masters) != len(wanted):
            raise ValueError('every floored parameter must belong to this optimizer')
        self.moment_floor = (masters, float(floor))

    def set_lr_scale(self, scale):
        """Every group's learning rate becomes its constructor rate times scale."""
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group['lr'] = base * scale

    @torch.no_grad()
    def step(self, max_norm=None, measure_norm=False):
        """Apply one AdamW step. measure_norm keeps the total FP32 gradient norm
        before any clipping in last_grad_norm (a 0-dim tensor; reading it is
        the caller's sync). max_norm scales the gradients down to that total
        norm when they exceed it."""
        present = [(p, m) for p, m in zip(self.parameters, self.masters) if p.grad is not None]
        if not present:
            raise RuntimeError('no gradients to apply')
        # FP32 gradient copies live only for this step, and each bf16 gradient
        # is released once copied: same law, without holding a second FP32
        # gradient set between steps (12 GB for a ~3B-parameter full decoder).
        for p, m in present:
            m.grad = torch.empty_like(m)
        torch._foreach_copy_([m.grad for _, m in present], [p.grad for p, _ in present])
        active = {id(m) for _, m in present}
        for p, m in zip(self.parameters, self.masters):
            p.grad = None
            if id(m) not in active:
                m.grad = None
        if self.moment_floor is not None:
            masters, floor = self.moment_floor
            for m in masters:
                state = self.optimizer.state.get(m)
                if state is not None and 'exp_avg_sq' in state:
                    state['exp_avg_sq'].clamp_(min=floor)
        self.last_grad_norm = None
        if max_norm is not None or measure_norm:
            grads = [m.grad for _, m in present]
            total = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.0)), 2.0)
            self.last_grad_norm = total
            if max_norm is not None:
                # clip_grad_norm_'s law: the factor is 1.0 exactly when the norm is within the limit.
                torch._foreach_mul_(grads, torch.clamp(max_norm / (total + 1e-6), max=1.0))
        self.optimizer.step()
        torch._foreach_copy_([p for p, _ in present], [m for _, m in present])
        for _, m in present:
            m.grad = None
        self.steps += 1

    def zero_grad(self):
        for p in self.parameters:
            p.grad = None

    def second_moments(self):
        """Adam's second-moment estimate of every parameter, in ``self.parameters`` order
        (None for a parameter that has not been stepped)."""
        state = self.optimizer.state
        return [state[m]['exp_avg_sq'].detach() if m in state and 'exp_avg_sq' in state[m] else None
                for m in self.masters]

    def load_second_moments(self, values, steps):
        """EXPERIMENTAL (brush-mask test, second batch): start from another run's second moments.
        ``values`` in ``self.parameters`` order (None = start that parameter fresh); the first
        moments start at zero and Adam's step count at ``steps``, so the bias correction treats the
        second moments as an estimate over that many steps and the first step is a tenth of a
        full one (momentum builds from zero)."""
        if len(values) != len(self.masters):
            raise ValueError('one second-moment tensor (or None) per parameter required')
        state = self.optimizer.state_dict()
        state['state'] = {i: {'step': torch.tensor(float(steps)), 'exp_avg': torch.zeros_like(m),
                              'exp_avg_sq': torch.zeros_like(m) if v is None else v.detach().to(m.device, m.dtype).clone()}
                          for i, (m, v) in enumerate(zip(self.masters, values))}
        self.optimizer.load_state_dict(state)

    def state_dict(self):
        return {'masters': [m.detach() for m in self.masters], 'optimizer': self.optimizer.state_dict(),
                'steps': self.steps}

    def load_state_dict(self, state):
        with torch.no_grad():
            for m, saved in zip(self.masters, state['masters']):
                m.copy_(saved)
            for p, m in zip(self.parameters, self.masters):
                p.copy_(m)
        self.optimizer.load_state_dict(state['optimizer'])
        self.steps = state['steps']
