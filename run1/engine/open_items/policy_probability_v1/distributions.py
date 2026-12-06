"""Differentiable primitives for adopted Round 13 §§3,4.2.

These operate on actual head tensors at temperature 1, without top-k or
invalid resampling. They do not instantiate a trained action decoder.
"""
import copy
import math
import torch
import torch.nn.functional as F
from action_units_v2 import canonical


def _tensor(value, *, vector=False, device=None):
    result = torch.as_tensor(value, dtype=torch.float64, device=device)
    if result.ndim != (1 if vector else 0) or not bool(torch.isfinite(result).all()):
        raise ValueError('finite scalar/vector head tensors required')
    return result


def _observed(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('finite detached original-unit observation required')
    return float(value)


def _generator(generator, device):
    if not isinstance(generator, torch.Generator) or generator.device != torch.device(device):
        raise ValueError('explicit generator on the head device required; no global RNG fallback')


class Categorical:
    def __init__(self, values, logits):
        self.values = tuple(copy.deepcopy(values)); self.logits = _tensor(logits, vector=True)
        keys = [canonical(v) for v in self.values]
        if not keys or len(set(keys)) != len(keys) or len(keys) != len(self.logits):
            raise ValueError('complete unique legal categorical support must match logits')
        self._indices = {k: i for i, k in enumerate(keys)}
        self.forced = len(keys) == 1

    def log_prob(self, value, *, normalized=False):
        index = self._indices.get(canonical(value))
        if index is None: return self.logits.sum()*0-float('inf')
        return F.log_softmax(self.logits, dim=0)[index]

    def sample(self, generator):
        _generator(generator, self.logits.device)
        with torch.no_grad():
            i = 0 if self.forced else int(torch.multinomial(F.softmax(self.logits, dim=0), 1, generator=generator))
            return copy.deepcopy(self.values[i])


class Bernoulli:
    forced = False
    def __init__(self, logit): self.logit = _tensor(logit)
    def log_prob(self, value, *, normalized=False):
        if type(value) is not bool: raise ValueError('presence decisions are literal booleans')
        return F.logsigmoid(self.logit if value else -self.logit)
    def sample(self, generator):
        _generator(generator, self.logit.device)
        with torch.no_grad():
            return bool(torch.rand((), dtype=torch.float64, device=self.logit.device, generator=generator)
                < torch.sigmoid(self.logit))


class CardinalityBernoulli:
    """Exact log-space Poisson-binomial conditioning, e.g. 256 x knots/2–64.

    Complete-vector likelihood subtracts the exact normalizer. Sequential
    suffix-DP arithmetic samples that same law without a network resample.
    """
    def __init__(self, logits, minimum, maximum):
        self.logits = _tensor(logits, vector=True)
        if (type(minimum) is not int or type(maximum) is not int
                or not 0 <= minimum <= maximum <= len(self.logits)):
            raise ValueError('valid declared cardinality interval required')
        self.minimum = minimum; self.maximum = maximum
        self.forced = minimum == maximum and minimum in (0, len(self.logits))

    @staticmethod
    def _advance(dp, logit, maximum):
        off = F.logsigmoid(-logit); on = F.logsigmoid(logit)
        # No logaddexp(-inf,-inf) cells: those have undefined gradients.
        return torch.cat((dp[:1]+off, torch.logaddexp(dp[1:]+off, dp[:-1]+on), dp[-1:]+on))[:maximum+1]

    def _dp(self, logits):
        dp = self.logits.new_zeros(1)
        for logit in logits: dp = self._advance(dp, logit, self.maximum)
        return dp

    def log_normalizer(self):
        return torch.logsumexp(self._dp(self.logits)[self.minimum:self.maximum+1], dim=0)

    def log_prob(self, value, *, normalized=False):
        if len(value) != len(self.logits) or any(type(v) is not bool for v in value):
            raise ValueError('complete literal boolean knot vector required')
        if not self.minimum <= sum(value) <= self.maximum: return self.logits.sum()*0-float('inf')
        bits = torch.tensor(value, dtype=torch.bool, device=self.logits.device)
        return torch.where(bits, F.logsigmoid(self.logits), F.logsigmoid(-self.logits)).sum()-self.log_normalizer()

    def sample(self, generator):
        _generator(generator, self.logits.device)
        with torch.no_grad():
            n = len(self.logits)
            suffix = [None]*(n+1); suffix[n] = self.logits.new_zeros(1)
            for i in range(n-1, -1, -1): suffix[i] = self._advance(suffix[i+1], self.logits[i], self.maximum)
            chosen = 0; bits = []
            for i, logit in enumerate(self.logits):
                alternatives = []
                for bit in (False, True):
                    low = max(0, self.minimum-chosen-int(bit))
                    high = min(n-i-1, self.maximum-chosen-int(bit))
                    if low <= high:
                        mass = torch.logsumexp(suffix[i+1][low:high+1], dim=0)
                        alternatives.append((bit, F.logsigmoid(logit if bit else -logit)+mass))
                if len(alternatives) == 1: bit = alternatives[0][0]
                else:
                    lp = torch.stack([p for _, p in alternatives]); p = F.softmax(lp, dim=0)[1]
                    bit = bool(torch.rand((), dtype=torch.float64, device=self.logits.device, generator=generator) < p)
                bits.append(bit); chosen += int(bit)
            return tuple(bits)


class UniformInteger:
    """Fixed unlearned integer law; actual GrainSeed 0…2147483647 retains support."""
    def __init__(self, low, high, *, device='cpu'):
        if (type(low) is not int or type(high) is not int or not low <= high
                or not -(2**63) <= low <= high < 2**63-1):
            raise ValueError('declared interval must fit the integer sampler')
        self.low = low; self.high = high; self.device = torch.device(device); self.forced = low == high
    def log_prob(self, value, *, normalized=False):
        if type(value) is not int: raise ValueError('seed/count must retain its exact integer type')
        return torch.tensor(-math.log(self.high-self.low+1) if self.low <= value <= self.high else -float('inf'),
            dtype=torch.float64, device=self.device)
    def sample(self, generator):
        _generator(generator, self.device)
        return self.low if self.forced else int(torch.randint(self.low, self.high+1, (), device=self.device, generator=generator))


class CensoredNormal:
    """One Gaussian in original units plus distinct default atoms.

    Boundary tail mass and coincident default mass are merged. No Gaussian
    density is added to an interior default atom. A continuous SFT log-density
    alone receives the range Jacobian; atom probabilities do not.
    """
    def __init__(self, low, high, mean, log_scale, *, defaults=(), atom_logits=None):
        self.low = _observed(low); self.high = _observed(high)
        if self.low > self.high or not math.isfinite(self.high-self.low): raise ValueError('finite ordered domain required')
        self.mean = _tensor(mean); self.log_scale = _tensor(log_scale, device=self.mean.device)
        self.defaults = tuple(dict.fromkeys(_observed(v) for v in defaults))
        if any(not self.low <= v <= self.high for v in self.defaults): raise ValueError('default outside declared field domain')
        self.atom_logits = self.mean.new_zeros(1) if atom_logits is None else _tensor(atom_logits, vector=True, device=self.mean.device)
        if len(self.atom_logits) != len(self.defaults)+1: raise ValueError('one normal head plus one head per distinct default value required')
        self.forced = self.low == self.high
        self._zero = self.mean*0+self.log_scale*0+self.atom_logits.sum()*0
        if not self.forced:
            # Round 13 §3: the selected floor is 10^-3 of the ORIGINAL range.
            floor = 1e-3*(self.high-self.low)
            if floor == 0: raise ValueError('field range below representable scale-floor precision')
            self.log_sigma = torch.maximum(self.log_scale, self.log_scale.new_tensor(math.log(floor)))
            self.sigma = self.log_sigma.exp()
            if not bool(torch.isfinite(self.sigma)): raise ValueError('nonfinite Gaussian scale; no unselected upper clamp')
        self.log_weights = F.log_softmax(self.atom_logits, dim=0)
        self.atoms = tuple(dict.fromkeys((self.low, self.high, *self.defaults)))

    def atom_log_mass(self, value):
        value = _observed(value)
        if value not in self.atoms: return self._zero-float('inf')
        if self.forced: return self._zero if value == self.low else self._zero-float('inf')
        terms = []
        if value == self.low: terms.append(self.log_weights[0]+torch.special.log_ndtr((self.low-self.mean)/self.sigma))
        if value == self.high: terms.append(self.log_weights[0]+torch.special.log_ndtr((self.mean-self.high)/self.sigma))
        terms.extend(self.log_weights[i+1] for i, default in enumerate(self.defaults) if default == value)
        return terms[0] if len(terms) == 1 else torch.logsumexp(torch.stack(terms), dim=0)

    def log_prob(self, value, *, normalized=False):
        value = _observed(value)
        if value in self.atoms: return self.atom_log_mass(value)
        if not self.low < value < self.high: return self._zero-float('inf')
        z = (value-self.mean)/self.sigma
        lp = self.log_weights[0]-.5*z.square()-self.log_sigma-.5*math.log(2*math.pi)
        return lp+math.log(self.high-self.low) if normalized else lp

    def interior_log_mass(self):
        return self.normal_interval_log_mass(self.low, self.high)

    def normal_interval_log_mass(self, low, high):
        low = _observed(low); high = _observed(high)
        if not self.low <= low <= high <= self.high: raise ValueError('interval outside the original field domain')
        if self.forced or low == high: return self._zero-float('inf')
        lo = (low-self.mean)/self.sigma; hi = (high-self.mean)/self.sigma
        # Use survival probabilities in the positive tail to avoid 1-1.
        a, b = (torch.special.log_ndtr(-lo), torch.special.log_ndtr(-hi)) if bool(lo >= 0) else (
            torch.special.log_ndtr(hi), torch.special.log_ndtr(lo))
        x = b-a
        if not bool(x < 0):
            raise ValueError('interval mass unresolved at float64 precision; no NaN score or clamp')
        logdiff = torch.log1p(-x.exp()) if bool(x < -math.log(2)) else torch.log(-torch.expm1(x))
        return self.log_weights[0]+a+logdiff

    def sample(self, generator):
        _generator(generator, self.mean.device)
        with torch.no_grad():
            if self.forced: return self.low
            component = int(torch.multinomial(self.log_weights.exp(), 1, generator=generator))
            if component: return self.defaults[component-1]
            latent = self.mean+self.sigma*torch.randn((), dtype=torch.float64, device=self.mean.device, generator=generator)
            return float(latent.clamp(self.low, self.high))
