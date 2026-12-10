"""
Statistics module for the 3 Cups 1 Ball simulator.

Pure math — contains NO pygame imports. Provides:
- binomial PMF/CDF (via math.comb)
- normal PDF/CDF (via math.erf) for the de Moivre–Laplace approximation
- MonteCarloRunner: a batched simulator with a step() API so the UI can run
  hundreds of thousands of rounds without ever freezing (N rounds/frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from numpy.random import Generator


# --------------------------------------------------------------------------- #
# Binomial distribution
# --------------------------------------------------------------------------- #
def binom_pmf(n: int, k: int, p: float) -> float:
    """P(X = k) = C(n, k) * p^k * (1-p)^(n-k) for X ~ Binomial(n, p)."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p}")
    if k < 0 or k > n:
        return 0.0
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    log_prob = (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )
    return math.exp(log_prob)


def binom_cdf(n: int, k: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(binom_pmf(n, i, p) for i in range(k + 1)))


# --------------------------------------------------------------------------- #
# Normal distribution (de Moivre–Laplace approximation of the binomial)
# --------------------------------------------------------------------------- #
def normal_pdf(x: float, mu: float, sigma: float) -> float:
    """Gaussian density at x."""
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))


def normal_cdf(x: float, mu: float, sigma: float) -> float:
    """
    Φ((x - mu) / sigma) computed with math.erf:

        Φ(z) = 0.5 * (1 + erf(z / sqrt(2)))
    """
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def binomial_stats(n: int, p: float) -> Dict[str, object]:
    """
    Everything the DISTRIBUTIONS screen needs for B(n, p):
    mean, variance, std, full PMF, full CDF, and a densely sampled normal
    curve for the overlay.
    """
    mean = n * p
    var = n * p * (1.0 - p)
    std = math.sqrt(var)

    pmf = [binom_pmf(n, k, p) for k in range(n + 1)]
    cdf: List[float] = []
    running = 0.0
    for prob in pmf:
        running += prob
        cdf.append(min(1.0, running))

    if std > 0:
        xs = np.linspace(max(0.0, mean - 4 * std), min(n, mean + 4 * std), 200)
        ys = np.array([normal_pdf(x, mean, std) for x in xs])
    else:
        xs = np.array([mean], dtype=float)
        ys = np.array([normal_pdf(mean, mean, 1.0)])

    return {
        "mean": mean,
        "var": var,
        "std": std,
        "pmf": pmf,
        "cdf": cdf,
        "normal_xs": xs,
        "normal_ys": ys,
    }


# --------------------------------------------------------------------------- #
# Batched Monte Carlo simulation
# --------------------------------------------------------------------------- #
@dataclass
class MonteCarloConfig:
    """Parameters for one Monte Carlo run."""
    total_rounds: int = 10_000
    dealer_probs: Optional[np.ndarray] = None    # None => uniform fair ball placement
    guesser_probs: Optional[np.ndarray] = None   # None => uniform random guesser
    batch_size: int = 500                        # rounds per step() call
    block_size: int = 25                         # rounds per histogram block


class MonteCarloRunner:
    """
    Runs a Monte Carlo simulation in batches.

    Usage from a 60 FPS game loop:

        runner = MonteCarloRunner(config)
        # once per frame while not done:
        done = runner.step(rng)

    The runner never blocks for more than one batch (~a millisecond), so the
    UI stays responsive and can draw a progress bar.
    """

    def __init__(self, config: MonteCarloConfig):
        self.config = config
        self.rounds_done = 0
        self.wins = 0
        self.running_proportions: List[float] = []  # win rate sampled after each batch
        self.block_wins: List[int] = []             # wins per block (histogram data)
        self._partial_block = np.zeros(0, dtype=bool)
        self._is_done = False

    # ------------------------------------------------------------------ #
    def step(self, rng: Generator) -> bool:
        """
        Run one batch of rounds. Returns True when the simulation is complete.
        """
        if self._is_done:
            return True

        remaining = self.config.total_rounds - self.rounds_done
        if remaining <= 0:
            self._is_done = True
            return True

        n = min(self.config.batch_size, remaining)
        from engine import GameEngine  # imported here to keep the module flat

        batch = GameEngine.simulate_batch(
            rng, n, self.config.dealer_probs, self.config.guesser_probs
        )
        self.wins += int(batch.sum())
        self.rounds_done += n
        self.running_proportions.append(self.wins / self.rounds_done)
        self._accumulate_blocks(batch)

        if self.rounds_done >= self.config.total_rounds:
            self._is_done = True
        return self._is_done

    def _accumulate_blocks(self, batch: np.ndarray) -> None:
        """Split the batch into fixed-size blocks and count wins per block."""
        stream = np.concatenate([self._partial_block, batch])
        n_blocks = len(stream) // self.config.block_size
        if n_blocks == 0:
            self._partial_block = stream
            return
        cut = n_blocks * self.config.block_size
        blocks = stream[:cut].reshape(n_blocks, self.config.block_size)
        self.block_wins.extend(int(b.sum()) for b in blocks)
        self._partial_block = stream[cut:]

    # ------------------------------------------------------------------ #
    @property
    def progress(self) -> float:
        if self.config.total_rounds <= 0:
            return 1.0
        return self.rounds_done / self.config.total_rounds

    @property
    def current_win_rate(self) -> float:
        return self.wins / self.rounds_done if self.rounds_done > 0 else 0.0

    @property
    def is_done(self) -> bool:
        return self._is_done

    def reset(self) -> None:
        """Reset the runner to its initial state for a new simulation."""
        self.rounds_done = 0
        self.wins = 0
        self.running_proportions = []
        self.block_wins = []
        self._partial_block = np.zeros(0, dtype=bool)
        self._is_done = False

    def theoretical_win_rate(self) -> float:
        """Expected win rate for the configured distributions (1/3 when uniform)."""
        if self.config.dealer_probs is None or self.config.guesser_probs is None:
            return 1.0 / 3.0
        d = np.asarray(self.config.dealer_probs, dtype=float)
        g = np.asarray(self.config.guesser_probs, dtype=float)
        return float(np.dot(d / d.sum(), g / g.sum()))

    def theoretical_theory_line(self) -> float:
        """Backward-compatible alias for theoretical_win_rate()."""
        return self.theoretical_win_rate()
