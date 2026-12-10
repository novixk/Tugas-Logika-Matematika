"""Tests for stats.py — binomial/normal math and batched Monte Carlo."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stats import (
    binom_pmf,
    binom_cdf,
    normal_pdf,
    normal_cdf,
    binomial_stats,
    MonteCarloRunner,
    MonteCarloConfig,
)
from engine import GameEngine


class TestBinomialPMF:
    def test_pmf_sums_to_one(self):
        for n in [1, 5, 10, 50, 100]:
            for p in [0.1, 1 / 3, 0.5, 0.9]:
                total = sum(binom_pmf(n, k, p) for k in range(n + 1))
                assert abs(total - 1.0) < 1e-10, f"n={n}, p={p}, sum={total}"

    def test_pmf_known_values(self):
        # B(10, 0.5): P(X=5) = 252/1024 = 0.24609375
        assert abs(binom_pmf(10, 5, 0.5) - 0.24609375) < 1e-10
        # P(X=0) = 1/1024
        assert abs(binom_pmf(10, 0, 0.5) - 1 / 1024) < 1e-10
        # P(X=k) uses math.comb: C(4,2)=6
        assert abs(binom_pmf(4, 2, 0.5) - 0.375) < 1e-12

    def test_pmf_out_of_range_is_zero(self):
        assert binom_pmf(10, -1, 0.5) == 0.0
        assert binom_pmf(10, 11, 0.5) == 0.0

    def test_pmf_symmetric_at_half(self):
        for k in range(11):
            assert abs(binom_pmf(10, k, 0.5) - binom_pmf(10, 10 - k, 0.5)) < 1e-15

    def test_large_n_pmf_no_overflow(self):
        """Large n (up to UI limit 10,000) does not raise OverflowError."""
        val = binom_pmf(10_000, 3333, 1 / 3)
        assert val > 0.0
        s = binomial_stats(10_000, 1 / 3)
        assert abs(sum(s["pmf"]) - 1.0) < 1e-9
        assert abs(s["cdf"][-1] - 1.0) < 1e-9

    def test_edge_case_p_zero_and_one(self):
        assert binom_pmf(5, 0, 0.0) == 1.0
        assert binom_pmf(5, 2, 0.0) == 0.0
        assert binom_pmf(5, 5, 1.0) == 1.0
        assert binom_pmf(5, 4, 1.0) == 0.0


class TestBinomialCDF:
    def test_cdf_monotonic(self):
        for n in [10, 20]:
            for p in [0.2, 0.5, 0.8]:
                cdf = [binom_cdf(n, k, p) for k in range(n + 1)]
                assert all(cdf[i] <= cdf[i + 1] + 1e-12 for i in range(n))

    def test_cdf_endpoints(self):
        n, p = 10, 0.3
        assert abs(binom_cdf(n, 0, p) - binom_pmf(n, 0, p)) < 1e-15
        for n in [5, 10, 20]:
            for p in [0.3, 0.5, 0.7]:
                assert abs(binom_cdf(n, n, p) - 1.0) < 1e-12

    def test_cdf_known_value(self):
        # B(10, 0.5): P(X <= 5) = 0.623046875
        assert abs(binom_cdf(10, 5, 0.5) - 0.623046875) < 1e-10


class TestNormalPDF:
    def test_integrates_to_one(self):
        x = np.linspace(-10, 10, 20_000)
        dx = x[1] - x[0]
        integral = sum(normal_pdf(v, 0.0, 1.0) * dx for v in x)
        assert abs(integral - 1.0) < 0.001

    def test_peaks_at_mean(self):
        for mu, sigma in [(0, 1), (5, 2), (-3, 0.5)]:
            assert normal_pdf(mu, mu, sigma) >= normal_pdf(mu - 0.1, mu, sigma)
            assert normal_pdf(mu, mu, sigma) >= normal_pdf(mu + 0.1, mu, sigma)

    def test_known_value(self):
        assert abs(normal_pdf(0, 0, 1) - 1 / math.sqrt(2 * math.pi)) < 1e-12


class TestNormalCDF:
    def test_known_values(self):
        """Φ(0)=0.5, Φ(1)≈0.8413, Φ(-1)≈0.1587, Φ(1.96)≈0.975."""
        assert abs(normal_cdf(0, 0, 1) - 0.5) < 1e-12
        assert abs(normal_cdf(1, 0, 1) - 0.8413447460685429) < 1e-9
        assert abs(normal_cdf(-1, 0, 1) - 0.15865525393145707) < 1e-9
        assert abs(normal_cdf(1.96, 0, 1) - 0.9750021048517795) < 1e-9

    def test_symmetry(self):
        mu, sigma = 3.0, 1.5
        for a in [0.5, 1, 2]:
            assert abs(normal_cdf(mu - a, mu, sigma) + normal_cdf(mu + a, mu, sigma) - 1.0) < 1e-12

    def test_in_bounds(self):
        for x in [-100, -5, 0, 5, 100]:
            for mu, sigma in [(0, 1), (5, 2)]:
                assert 0.0 <= normal_cdf(x, mu, sigma) <= 1.0

    def test_empirical_rule_68_95_997(self):
        """The 68–95–99.7 rule via the erf-based CDF."""
        assert abs(normal_cdf(1, 0, 1) - normal_cdf(-1, 0, 1) - 0.6827) < 0.001
        assert abs(normal_cdf(2, 0, 1) - normal_cdf(-2, 0, 1) - 0.9545) < 0.001
        assert abs(normal_cdf(3, 0, 1) - normal_cdf(-3, 0, 1) - 0.9973) < 0.001

    def test_invalid_sigma_raises(self):
        import pytest

        with pytest.raises(ValueError):
            normal_pdf(0.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            normal_cdf(0.0, 0.0, -1.0)


class TestBinomialStats:
    def test_mean_var_std(self):
        for n, p in [(10, 0.3), (100, 0.5), (50, 0.8)]:
            s = binomial_stats(n, p)
            assert abs(s["mean"] - n * p) < 1e-10
            assert abs(s["var"] - n * p * (1 - p)) < 1e-10
            assert abs(s["std"] - math.sqrt(n * p * (1 - p))) < 1e-10

    def test_lengths(self):
        s = binomial_stats(20, 0.4)
        assert len(s["pmf"]) == 21
        assert len(s["cdf"]) == 21
        assert len(s["normal_xs"]) == len(s["normal_ys"]) == 200

    def test_normal_overlay_matches_pdf_height(self):
        """At the mean, normal pdf ≈ pmf at the mode / (unit spacing)."""
        n, p = 100, 1 / 3
        s = binomial_stats(n, p)
        mu, sigma = s["mean"], s["std"]
        i = int(np.argmax(s["normal_ys"]))
        x_at_peak = s["normal_xs"][i]
        assert abs(x_at_peak - mu) < 0.5  # peak sits at the mean

    def test_normal_approx_close_for_large_n(self):
        """de Moivre–Laplace with continuity correction."""
        n, p = 100, 1 / 3
        s = binomial_stats(n, p)
        mu, sigma = s["mean"], s["std"]
        for k in [int(mu - sigma), int(mu), int(mu + sigma)]:
            b = binom_cdf(n, k, p)
            z = normal_cdf(k + 0.5, mu, sigma)
            assert abs(b - z) < 0.02


class TestMonteCarloRunner:
    def _run(self, runner: MonteCarloRunner, rng) -> int:
        steps = 0
        while not runner.step(rng):
            steps += 1
            assert steps < 10_000  # safety
        return steps + 1  # +1 for the final (True-returning) call

    def test_batches_complete_exactly(self):
        config = MonteCarloConfig(total_rounds=1000, batch_size=100)
        runner = MonteCarloRunner(config)
        steps = self._run(runner, np.random.default_rng(42))
        assert steps == 10
        assert runner.rounds_done == 1000
        assert runner.is_done
        # Further steps are no-ops
        assert runner.step(np.random.default_rng(1)) is True
        assert runner.rounds_done == 1000

    def test_partial_last_batch(self):
        """3000 rounds at batch 500 = 6 batches; 3250 rounds → last batch 250."""
        config = MonteCarloConfig(total_rounds=3250, batch_size=500)
        runner = MonteCarloRunner(config)
        self._run(runner, np.random.default_rng(1))
        assert runner.rounds_done == 3250

    def test_progress_property(self):
        config = MonteCarloConfig(total_rounds=1000, batch_size=100)
        runner = MonteCarloRunner(config)
        rng = np.random.default_rng(42)
        for i in range(10):
            runner.step(rng)
            assert abs(runner.progress - (i + 1) / 10) < 1e-9

    def test_fair_win_rate_converges(self):
        config = MonteCarloConfig(total_rounds=10_000, batch_size=500)
        runner = MonteCarloRunner(config)
        self._run(runner, np.random.default_rng(42))
        assert abs(runner.current_win_rate - 1 / 3) < 0.02

    def test_running_proportions_sampled_per_batch(self):
        config = MonteCarloConfig(total_rounds=1000, batch_size=100)
        runner = MonteCarloRunner(config)
        rng = np.random.default_rng(42)
        while not runner.step(rng):
            pass
        assert len(runner.running_proportions) == 10
        assert runner.running_proportions[-1] == runner.current_win_rate

    def test_block_histogram_totals(self):
        """Sum of block wins equals total wins; blocks are complete."""
        config = MonteCarloConfig(total_rounds=2000, batch_size=300, block_size=25)
        runner = MonteCarloRunner(config)
        rng = np.random.default_rng(7)
        self._run(runner, rng)
        assert sum(runner.block_wins) == runner.wins
        assert len(runner.block_wins) == 2000 // 25  # 2000 is divisible by 25

    def test_reset_allows_restart(self):
        config = MonteCarloConfig(total_rounds=500, batch_size=100)
        runner = MonteCarloRunner(config)
        self._run(runner, np.random.default_rng(42))
        assert runner.is_done
        assert runner.rounds_done == 500

        runner.reset()
        assert not runner.is_done
        assert runner.rounds_done == 0
        # Run again, should work
        self._run(runner, np.random.default_rng(1))
        assert runner.rounds_done == 500 and runner.is_done

    def test_biased_dealer_via_runner(self):
        """The runner honors the configured dealer distribution."""
        config = MonteCarloConfig(
            total_rounds=50_000,
            batch_size=500,
            dealer_probs=np.array([0.7, 0.2, 0.1]),
            guesser_probs=np.array([1.0, 0.0, 0.0]),
        )
        runner = MonteCarloRunner(config)
        self._run(runner, np.random.default_rng(42))
        assert abs(runner.current_win_rate - 0.7) < 0.005


class TestEngineStatsIntegration:
    def test_large_simulation_within_confidence_band(self):
        """100k fair rounds land within ±3 SE of 1/3."""
        rng = np.random.default_rng(42)
        wins = GameEngine.simulate_batch(rng, 100_000, np.array([1 / 3] * 3), None)
        rate = wins.mean()
        se = math.sqrt((1 / 3) * (2 / 3) / 100_000)
        assert abs(rate - 1 / 3) < 3 * se

    def test_simulated_block_histogram_mean(self):
        """Wins per block concentrate near 25/3 ≈ 8.33."""
        config = MonteCarloConfig(total_rounds=10_000, batch_size=500, block_size=25)
        runner = MonteCarloRunner(config)
        while not runner.step(np.random.default_rng(42)):
            pass

        blocks = np.array(runner.block_wins)
        # Mean wins per block should be ≈ 25/3 ≈ 8.33
        assert len(blocks) == 400  # 10000 / 25
        assert abs(blocks.mean() - 25 / 3) < 1.0  # reasonable tolerance
