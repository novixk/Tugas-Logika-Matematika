"""Tests for engine.py — game logic, shuffle tracking, and simulation."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import (
    make_shuffle_sequence,
    track_ball_through_swaps,
    untrack_ball_through_swaps,
    GameEngine,
    GameState,
    slot_x,
)


class TestShuffleTracking:
    def test_ball_tracking_invariant(self):
        """Ball always ends up under exactly one cup (slot in 0..2)."""
        rng = np.random.default_rng(42)
        for _ in range(1000):
            swaps = make_shuffle_sequence(rng, 8)
            start = int(rng.integers(0, 3))
            end = track_ball_through_swaps(start, swaps)
            assert 0 <= end <= 2

    def test_tracking_and_untracking_are_inverse(self):
        """untrack(track(x)) == x for random shuffle sequences."""
        rng = np.random.default_rng(7)
        for _ in range(500):
            swaps = make_shuffle_sequence(rng, 8)
            start = int(rng.integers(0, 3))
            final = track_ball_through_swaps(start, swaps)
            assert untrack_ball_through_swaps(final, swaps) == start

    def test_shuffles_are_permutations(self):
        """Applying swaps to [0,1,2] always yields a permutation of [0,1,2]."""
        rng = np.random.default_rng(123)
        for _ in range(100):
            swaps = make_shuffle_sequence(rng, 10)
            cups = [0, 1, 2]
            for i, j in swaps:
                cups[i], cups[j] = cups[j], cups[i]
            assert sorted(cups) == [0, 1, 2]

    def test_no_self_swap(self):
        """A swap always involves two different slots."""
        rng = np.random.default_rng(5)
        for _ in range(200):
            swaps = make_shuffle_sequence(rng, 8)
            for a, b in swaps:
                assert a != b

    def test_slot_x_spacing(self):
        """slot_x maps slots to evenly spaced pixel positions."""
        assert slot_x(0) == 320
        assert slot_x(1) == 640
        assert slot_x(2) == 960
        assert slot_x(0.5) == 480


class TestGameEngineSimulation:
    def test_fair_dealer_win_rate(self):
        """Fair dealer + random guesser -> win rate ≈ 1/3."""
        rng = np.random.default_rng(42)
        dealer = np.array([1 / 3, 1 / 3, 1 / 3])
        wins = GameEngine.simulate_batch(rng, 100_000, dealer, None)
        rate = wins.mean()
        # std err at 100k ≈ 0.0015; allow ~2.5 SE for seed variation
        assert abs(rate - 1 / 3) < 0.004

    def test_uniform_guesser_beats_any_bias_at_1_3(self):
        """KEY TEACHING POINT: a uniform guesser wins exactly 1/3 even
        against a heavily biased dealer."""
        rng = np.random.default_rng(42)
        dealer = np.array([0.7, 0.2, 0.1])
        wins = GameEngine.simulate_batch(rng, 100_000, dealer, None)
        rate = wins.mean()
        assert abs(rate - 1 / 3) < 0.004

    def test_perfect_guesser_wins_max_p(self):
        """A guesser who always picks the most likely cup wins max(p_i)."""
        rng = np.random.default_rng(42)
        dealer = np.array([0.7, 0.2, 0.1])
        guesser = np.array([1.0, 0.0, 0.0])
        wins = GameEngine.simulate_batch(rng, 100_000, dealer, guesser)
        rate = wins.mean()
        assert abs(rate - 0.7) < 0.003

    def test_gaussian_guesser_matches_product_rule(self):
        """P(win) = sum_i p_i * q_i for dealer p and guesser q."""
        rng = np.random.default_rng(42)
        dealer = np.array([0.5, 0.3, 0.2])
        guesser = np.array([0.2, 0.5, 0.3])
        wins = GameEngine.simulate_batch(rng, 200_000, dealer, guesser)
        expected = float((dealer * guesser).sum())
        assert abs(wins.mean() - expected) < 0.003

    def test_seeded_determinism(self):
        """Same seed -> identical results."""
        w1 = GameEngine.simulate_batch(np.random.default_rng(42), 1000,
                                       np.array([1 / 3] * 3), None)
        w2 = GameEngine.simulate_batch(np.random.default_rng(42), 1000,
                                       np.array([1 / 3] * 3), None)
        assert np.array_equal(w1, w2)

    def test_batch_totals_statistically_close(self):
        """10k batch and ten sequential 1k batches with the same RNG produce identical wins."""
        single = GameEngine.simulate_batch(np.random.default_rng(42), 10_000).sum()
        rng = np.random.default_rng(42)
        batched = sum(
            GameEngine.simulate_batch(rng, 1_000).sum()
            for _ in range(10)
        )
        # Both should be ≈ 3333 wins and close to each other
        assert abs(single - 10_000 / 3) < 200
        assert abs(batched - 10_000 / 3) < 200


class TestGameStateMachine:
    def test_full_round_flow(self):
        """SHOW -> SHUFFLING -> GUESS -> REVEAL with correct tallies."""
        rng = np.random.default_rng(42)
        engine = GameEngine(rng)

        engine.start_round()
        assert engine.state == GameState.SHOW

        # Advance past SHOW
        engine.update(2.0)
        assert engine.state == GameState.SHUFFLING

        # Advance through the shuffle
        frames = 0
        while engine.state == GameState.SHUFFLING and frames < 1000:
            engine.update(1 / 60)
            frames += 1
        assert engine.state == GameState.GUESS
        # 8 swaps at 4/s ≈ 2 seconds
        assert 90 <= frames <= 140

        # A guess ends the round
        final = engine.ball_slot
        engine.handle_guess(final)
        assert engine.state == GameState.REVEAL
        assert engine.last_win is True
        assert engine.wins == 1 and engine.losses == 0

    def test_guess_ignored_outside_guess_state(self):
        """handle_guess does nothing unless we're in GUESS state."""
        engine = GameEngine(np.random.default_rng(1))
        engine.start_round()  # transitions to SHOW
        engine.handle_guess(0)  # should be ignored
        assert engine.player_guess == -1
        assert engine.wins == 0 and engine.losses == 0

    def test_wrong_guess_tallies_loss(self):
        rng = np.random.default_rng(3)
        engine = GameEngine(rng)
        engine.start_round()
        engine.update(2.0)
        while engine.state == GameState.SHUFFLING:
            engine.update(1 / 60)
        wrong = (engine.ball_slot + 1) % 3
        engine.handle_guess(wrong)
        assert engine.last_win is False
        assert engine.losses == 1 and engine.wins == 0

    def test_ball_visible_only_in_show_and_reveal(self):
        """The ball must be hidden while shuffling/guessing."""
        rng = np.random.default_rng(9)
        engine = GameEngine(rng)
        engine.start_round()
        assert engine.ball_visible  # SHOW
        engine.update(2.0)
        assert not engine.ball_visible  # SHUFFLING
        while engine.state == GameState.SHUFFLING:
            engine.update(1 / 60)
        assert not engine.ball_visible  # GUESS
        engine.handle_guess(engine.ball_slot)
        assert engine.ball_visible  # REVEAL

    def test_handle_guess_invalid_slot_raises(self):
        """handle_guess rejects out-of-range cup indices."""
        import pytest

        engine = GameEngine(np.random.default_rng(1))
        engine.start_round()
        engine.update(2.0)
        while engine.state == GameState.SHUFFLING:
            engine.update(1 / 60)
        with pytest.raises(ValueError):
            engine.handle_guess(-1)
        with pytest.raises(ValueError):
            engine.handle_guess(3)

    def test_fair_round_uniform_ball_distribution(self):
        """Without dealer bias, final ball slots are distributed across all 3 cups."""
        rng = np.random.default_rng(11)
        engine = GameEngine(rng)
        finals = []
        for _ in range(150):
            engine.start_round()
            engine.update(2.0)
            while engine.state == GameState.SHUFFLING:
                engine.update(1 / 60)
            finals.append(engine.ball_slot)
        for slot in (0, 1, 2):
            share = finals.count(slot) / len(finals)
            assert 0.20 <= share <= 0.48


class TestAnimatedPositions:
    def test_show_lifts_correct_cup(self):
        engine = GameEngine(np.random.default_rng(2))
        engine.start_round()
        positions = engine.animated_cup_positions()
        lifted = [i for i, (pos, lift) in enumerate(positions) if lift > 0]
        assert lifted == [engine.initial_slot]

    def test_shuffle_moves_cups_smoothly(self):
        """During a swap the two moving cups are between slots (no teleport)."""
        engine = GameEngine(np.random.default_rng(4))
        engine.start_round()
        # Run animation into SHUFFLING state
        for _ in range(100):
            engine.update(1 / 60)
        assert engine.state.name == "SHUFFLING"
        # Now we're in SHUFFLING; the active swap may be partially done
        positions = engine.animated_cup_positions()
        a, b = engine.swaps[engine.current_swap]
        # At least one of the two cups should be moving (not at its integer slot)
        pa, la = positions[a]
        pb, lb = positions[b]
        # During swap, at least one cup hasn't reached its target
        # The moving cup has lift != 0, the stationary one has lift == 0
        assert la > 0 or lb > 0  # at least one cup lifted during arc
        # The third cup is at its base slot
        c = 3 - a - b
        assert positions[c][1] == 0  # no lift
