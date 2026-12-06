"""Strict-neighbour and ordered-luminance original-unit mixed measures.

Round 13 §3: active parametric splits must be strictly between neighbours;
boundary/default atoms survive only when strict order permits them. This is a
normalized conditional primitive, not a complete parametric-curve compiler.
"""
import math
import torch
from .distributions import CensoredNormal, _observed, _generator


class ConditionalCensoredNormal:
    def __init__(self, base, previous, following):
        if type(base) is not CensoredNormal: raise ValueError('exact original-field censored measure required')
        self.base = base; self.previous = _observed(previous); self.following = _observed(following)
        if self.previous >= self.following: raise ValueError('no strictly ordered interval')
        self.low = max(base.low, self.previous); self.high = min(base.high, self.following)
        self.atoms = tuple(v for v in base.atoms if self.previous < v < self.following)
        self._normal = self.low < self.high
        self._components = [(v, base.atom_log_mass(v)) for v in self.atoms]
        if self._normal:
            if not math.nextafter(self.low, self.high) < self.high:
                raise ValueError('no representable strict continuous interior; no forced rounding')
            self._components.append((None, base.normal_interval_log_mass(self.low, self.high)))
        if not self._components: raise ValueError('strict interval has no probability support')
        self._masses = torch.stack([lp for _, lp in self._components])
        self.log_normalizer = torch.logsumexp(self._masses, dim=0)
        if not bool(torch.isfinite(self.log_normalizer)): raise ValueError('strict support not numerically resolvable')
        self.forced = len(self._components) == 1 and not self._normal

    def log_prob(self, value, *, normalized=False):
        value = _observed(value)
        if not self.previous < value < self.following: return self.base._zero-float('inf')
        return self.base.log_prob(value, normalized=normalized)-self.log_normalizer

    def sample(self, generator):
        _generator(generator, self.base.mean.device)
        with torch.no_grad():
            index = 0 if len(self._components) == 1 else int(torch.multinomial(
                torch.softmax(self._masses, dim=0), 1, generator=generator))
            atom, _ = self._components[index]
            if atom is not None: return atom
            # One uniform draw, deterministic bounded inverse-CDF arithmetic.
            # There is no rejected candidate draw, retry or normal-tail clamp.
            u = torch.randint(1, 2**53, (), device=self.base.mean.device, generator=generator).to(torch.float64)/(2**53)
            log_u = u.log(); total = self.base.normal_interval_log_mass(self.low, self.high)
            left, right = self.low, self.high
            for _ in range(64):
                middle = left+(right-left)/2
                if middle in (left, right): break
                log_cdf = self.base.normal_interval_log_mass(self.low, middle)-total
                if bool(log_cdf < log_u): left = middle
                else: right = middle
            value = left+(right-left)/2
            # The selected component was continuous. Float64 rounding must not
            # silently turn its quantile into a boundary atom, even when that
            # global atom is legal under the broader neighbour interval.
            if not self.low < value < self.high or not self.previous < value < self.following:
                raise ValueError('strict quantile unresolved at float64 precision; no resampling')
            return value


class LuminanceCensoring:
    def __init__(self, previous, mean, log_scale):
        self.previous = _observed(previous)
        if not 0 <= self.previous <= 1: raise ValueError('actual preceding luminance threshold must be in[0,1]')
        # Floor remains10^-3 of the ORIGINAL schema field range[0,1]. The
        # narrowed conditional interval must not shrink that floor, and SFT's
        # normalized coordinates remain the original field coordinates.
        self.base = CensoredNormal(0., 1., mean, log_scale)
        self._conditional = CensoredNormal(self.previous, 1., self.base.mean, self.base.log_sigma)
        self.forced = self._conditional.forced
        self.atoms = self._conditional.atoms

    def log_prob(self, value, *, normalized=False):
        # The original range is1, so the original-coordinate Jacobian is0.
        return self._conditional.log_prob(value, normalized=False)

    def atom_log_mass(self, value): return self._conditional.atom_log_mass(value)

    def interior_log_mass(self): return self._conditional.interior_log_mass()

    def sample(self, generator): return self._conditional.sample(generator)
