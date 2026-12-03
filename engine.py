"""
Game engine for the 3 Cups 1 Ball simulator.

Pure game logic and probability — contains NO pygame imports, so it can be
unit-tested headlessly and reused by both the UI and the Monte Carlo simulator.

Model
-----
There are three SLOTS (screen positions, indices 0, 1, 2) and one ball.

Round flow:  SHOW -> SHUFFLING -> GUESS -> REVEAL
- SHOW:      the ball is briefly revealed under its starting cup
- SHUFFLING: the dealer swaps pairs of cups (animated by the UI)
- GUESS:     the player clicks a cup to guess where the ball is
- REVEAL:    the ball is revealed and the round is decided

The dealer can be BIASED: dealer_probs[i] is the probability that the ball
ends the round at slot i (a cheating dealer controls the final placement).
Therefore:

    P(win | you pick slot i) = dealer_probs[i]

which is the conditional probability displayed on the PLAY screen. A player
who guesses blindly (uniformly at random) wins sum_i (1/3)·p_i = 1/3 no
matter how biased the dealer is — bias only helps a player who tracks the
right cup.
"""
from __future__ import annotations

import math
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
from numpy.random import Generator

# Screen x-position of each slot's center (for the 1280 px window).
# Deliberately linear in the slot index: slot_x(s) = CUP_X[0] + s * spacing.
CUP_X = (320, 640, 960)
CUP_SPACING = CUP_X[1] - CUP_X[0]

# Animation tuning
SWAPS_PER_ROUND = 8     # cup swaps per shuffle
SWAP_SPEED = 4.0        # swaps per second while shuffling
SHOW_DURATION = 1.0     # seconds the ball stays revealed at round start


class GameState(Enum):
    SHOW = 0       # ball revealed under its starting cup
    SHUFFLING = 1  # dealer is swapping cups
    GUESS = 2      # waiting for the player to click a cup
    REVEAL = 3     # ball revealed; round decided


def make_shuffle_sequence(rng: Generator, n_swaps: int = SWAPS_PER_ROUND) -> List[Tuple[int, int]]:
    """
    Generate a random shuffle: a sequence of (slot_a, slot_b) swap pairs.

    Each swap exchanges whatever cups sit at those two slots.
    """
    swaps: List[Tuple[int, int]] = []
    for _ in range(n_swaps):
        a, b = rng.choice(3, size=2, replace=False)
        swaps.append((int(a), int(b)))
    return swaps


def track_ball_through_swaps(ball_start: int, swaps: List[Tuple[int, int]]) -> int:
    """
    Final slot of the ball: it starts at `ball_start` and moves whenever its
    current slot is swapped.
    """
    ball = ball_start
    for a, b in swaps:
        if ball == a:
            ball = b
        elif ball == b:
            ball = a
    return ball


def untrack_ball_through_swaps(ball_final: int, swaps: List[Tuple[int, int]]) -> int:
    """
    Inverse of track_ball_through_swaps: the starting slot that ends up at
    `ball_final` after applying the swaps.
    """
    ball = ball_final
    for a, b in reversed(swaps):
        if ball == a:
            ball = b
        elif ball == b:
            ball = a
    return ball


class GameEngine:
    """
    State machine for one interactive game, plus a vectorized headless
    batch simulator used by the Monte Carlo screen.
    """

    def __init__(self, rng: Generator, dealer_probs: Optional[np.ndarray] = None):
        self.rng = rng
        if dealer_probs is not None:
            self.dealer_probs = np.asarray(dealer_probs, dtype=float)
        else:
            self.dealer_probs = np.array([1 / 3, 1 / 3, 1 / 3])
        self.dealer_probs = self.dealer_probs / self.dealer_probs.sum()

        # Round state
        self.state = GameState.GUESS   # idle; call start_round() to begin
        self.swaps: List[Tuple[int, int]] = []
        self.ball_slot = 0             # current slot of the ball
        self.initial_slot = 0          # slot where the ball was revealed
        self.player_guess = -1
        self.last_win = False

        # Animation state
        self.current_swap = 0          # index of the swap being animated
        self.swap_progress = 0.0       # 0..1 progress within the current swap
        self.show_timer = 0.0          # seconds left in SHOW

        # Score tally
        self.wins = 0
        self.losses = 0
        # Per-slot tally for the conditional-probability panel:
        self.picks = [0, 0, 0]         # times the player picked slot i
        self.pick_wins = [0, 0, 0]     # times picking slot i won

    # ------------------------------------------------------------------ #
    # Round lifecycle
    # ------------------------------------------------------------------ #
    def start_round(self) -> None:
        """Begin a new round (enters SHOW)."""
        # Pick the ball's FINAL slot from the dealer's distribution, then
        # choose a starting slot so the animated shuffle really ends there.
        final_slot = int(self.rng.choice(3, p=self.dealer_probs))
        self.swaps = make_shuffle_sequence(self.rng)
        self.initial_slot = untrack_ball_through_swaps(final_slot, self.swaps)
        self.ball_slot = self.initial_slot

        self.current_swap = 0
        self.swap_progress = 0.0
        self.show_timer = SHOW_DURATION
        self.player_guess = -1
        self.last_win = False
        self.state = GameState.SHOW

    def update(self, dt: float) -> None:
        """Advance the round animation. Call once per frame with dt in seconds."""
        if self.state == GameState.SHOW:
            self.show_timer -= dt
            if self.show_timer <= 0.0:
                self.state = GameState.SHUFFLING

        elif self.state == GameState.SHUFFLING:
            self.swap_progress += SWAP_SPEED * dt
            while self.swap_progress >= 1.0 and self.current_swap < len(self.swaps):
                a, b = self.swaps[self.current_swap]
                if self.ball_slot == a:
                    self.ball_slot = b
                elif self.ball_slot == b:
                    self.ball_slot = a
                self.current_swap += 1
                self.swap_progress -= 1.0
            if self.current_swap >= len(self.swaps):
                self.swap_progress = 0.0
                self.state = GameState.GUESS

    def handle_guess(self, slot: int) -> None:
        """Record the player's guess for `slot` while in GUESS state."""
        if self.state != GameState.GUESS:
            return
        self.player_guess = slot
        self.last_win = (slot == self.ball_slot)
        self.picks[slot] += 1
        if self.last_win:
            self.wins += 1
            self.pick_wins[slot] += 1
        else:
            self.losses += 1
        self.state = GameState.REVEAL

    def next_round(self) -> None:
        """Start the next round (from REVEAL)."""
        if self.state == GameState.REVEAL:
            self.start_round()

    # ------------------------------------------------------------------ #
    # Animation helpers for the UI
    # ------------------------------------------------------------------ #
    def animated_cup_positions(self) -> List[Tuple[float, float]]:
        """
        Position of each of the three cups for drawing.

        Returns a list of (pos, lift) where `pos` is the cup's slot coordinate
        as a float (0.0 .. 2.0; convert to pixels with slot_x()) and `lift` is
        how many pixels the cup is raised (used to reveal the ball, and to arc
        one cup over the other during a swap).
        """
        positions = [(float(i), 0.0) for i in range(3)]

        if self.state == GameState.SHUFFLING and self.current_swap < len(self.swaps):
            a, b = self.swaps[self.current_swap]
            t = min(max(self.swap_progress, 0.0), 1.0)
            # The cup from a arcs over to b; the cup from b slides to a.
            positions[a] = (a + (b - a) * t, math.sin(math.pi * t) * 60.0)
            positions[b] = (b + (a - b) * t, 0.0)
        elif self.state == GameState.SHOW:
            positions[self.initial_slot] = (float(self.initial_slot), 100.0)
        elif self.state == GameState.REVEAL:
            positions[self.ball_slot] = (float(self.ball_slot), 100.0)
        return positions

    @property
    def ball_visible(self) -> bool:
        """The ball is drawn only in SHOW and REVEAL."""
        return self.state in (GameState.SHOW, GameState.REVEAL)

    def ball_screen_slot(self) -> int:
        """Slot whose cup the ball should be drawn under (SHOW or REVEAL)."""
        return self.initial_slot if self.state == GameState.SHOW else self.ball_slot

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    def reset_stats(self) -> None:
        self.wins = 0
        self.losses = 0
        self.picks = [0, 0, 0]
        self.pick_wins = [0, 0, 0]

    def get_win_rate(self) -> float:
        total = self.wins + self.losses
        return self.wins / total if total > 0 else 0.0

    def set_dealer_bias(self, fair_to_biased: float) -> None:
        """
        Set the dealer's distribution from a slider value in [0, 1].

        0.0 -> fair  [1/3, 1/3, 1/3]
        1.0 -> biased [0.7, 0.15, 0.15]  (cup 1 is "heavy")
        """
        t = min(max(fair_to_biased, 0.0), 1.0)
        p0 = 1 / 3 + t * (0.7 - 1 / 3)
        p_rest = (1.0 - p0) / 2.0
        self.dealer_probs = np.array([p0, p_rest, p_rest])

    # ------------------------------------------------------------------ #
    # Fast headless simulation (vectorized, no animation)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sample_categorical(
        rng: Generator, n: int, probs: np.ndarray
    ) -> np.ndarray:
        """
        Draw n samples from a categorical distribution over {0, 1, 2}.

        Uses inverse-CDF sampling (one uniform double per draw) instead of
        rng.choice(p=...), because rng.choice's rejection sampler consumes a
        size-dependent amount of entropy. With this method, running 100,000
        rounds in 500-round batches consumes the random stream identically to
        one 100,000-round call — same seed, identical results.
        """
        u = rng.random(n)
        cdf = np.cumsum(np.asarray(probs, dtype=float))
        cdf /= cdf[-1]  # guard against rounding so the last edge is exactly 1
        return np.searchsorted(cdf, u, side="right").clip(0, 2)

    @staticmethod
    def simulate_batch(
        rng: Generator,
        n_rounds: int,
        dealer_probs: np.ndarray,
        guesser_probs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Simulate `n_rounds` rounds at once. Returns a boolean array of wins.

        guesser_probs None -> uniform random guesser (wins exactly 1/3 in
        expectation against ANY dealer). Otherwise a probability vector over
        the guesser's cup choice.
        """
        ball = GameEngine._sample_categorical(rng, n_rounds, dealer_probs)
        if guesser_probs is None:
            guess = rng.integers(0, 3, size=n_rounds)
        else:
            guess = GameEngine._sample_categorical(rng, n_rounds, guesser_probs)
        return ball == guess


def slot_x(pos: float) -> int:
    """Convert a slot coordinate (float) to a screen x pixel."""
    return int(CUP_X[0] + pos * CUP_SPACING)
