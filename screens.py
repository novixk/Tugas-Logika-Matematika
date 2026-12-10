"""
Screen classes for the three main views: Play, Simulate, Distributions.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import pygame

from constants import WINDOW_WIDTH, COLORS
from charts import (
    ChartArea,
    create_chart_area,
    draw_axes,
    draw_bar_chart,
    draw_dashed_line,
    draw_line_chart,
    draw_progress_bar,
)
from engine import CUP_X, GameState, slot_x
from stats import MonteCarloConfig, MonteCarloRunner, binomial_stats

if TYPE_CHECKING:
    from engine import GameEngine


class PlayScreen:
    """Interactive 3 cups game screen."""

    CUP_BASE_Y = 420
    CUP_WIDTH = 170
    CUP_HEIGHT = 110

    def __init__(
        self,
        engine: "GameEngine",
        font_title: pygame.font.Font,
        font_huge: pygame.font.Font,
        font_label: pygame.font.Font,
    ):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.show_explanation = True

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events for this screen."""
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        mouse_x, mouse_y = event.pos
        # Ignore clicks in the top navigation bar
        if mouse_y < 60:
            return

        if self.engine.state == GameState.GUESS:
            if 220 <= mouse_y <= 470:
                for cup_idx, cup_x in enumerate(CUP_X):
                    if abs(mouse_x - cup_x) < 120:
                        self.engine.handle_guess(cup_idx)
                        break
        elif self.engine.state == GameState.REVEAL:
            self.engine.next_round()

    def update(self, dt: float) -> None:
        """Update game state."""
        self.engine.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the PLAY screen."""
        title = self.font_title.render("PLAY – 3 Cups 1 Ball", True, COLORS["TEXT_PRIMARY"])
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 64))

        if self.show_explanation:
            self._draw_explanation(surface)

        # Draw ball underneath its cup when visible (SHOW or REVEAL)
        if self.engine.ball_visible:
            ball_cx = slot_x(self.engine.ball_screen_slot())
            ball_y = self.CUP_BASE_Y - 24
            pygame.draw.circle(surface, COLORS["BALL"], (ball_cx, ball_y), 24)
            pygame.draw.circle(surface, (255, 235, 100), (ball_cx - 6, ball_y - 6), 7)

        # Draw cups sorted by lift so an arcing cup renders above sliding ones
        positions = self.engine.animated_cup_positions()
        render_order = sorted(range(3), key=lambda idx: positions[idx][1])
        for slot_idx in render_order:
            pos, lift = positions[slot_idx]
            cx = slot_x(pos)
            self._draw_cup(surface, cx, self.CUP_BASE_Y - int(lift), slot_idx)

        # Static slot labels underneath the cups
        for idx, cx in enumerate(CUP_X):
            slot_label = self.font_label.render(f"Cup {idx + 1}", True, COLORS["TEXT_SECONDARY"])
            surface.blit(slot_label, slot_label.get_rect(midtop=(cx, self.CUP_BASE_Y + 14)))

        self._draw_score(surface)

        if self.engine.state == GameState.SHOW:
            self._draw_instruction(surface, "Watch the ball...")
        elif self.engine.state == GameState.SHUFFLING:
            self._draw_instruction(surface, "Shuffling...")
        elif self.engine.state == GameState.GUESS:
            self._draw_instruction(surface, "Click a cup to guess!", COLORS["GOOD"])
        elif self.engine.state == GameState.REVEAL:
            outcome = (
                "CORRECT!"
                if self.engine.last_win
                else f"WRONG! Ball was under Cup {self.engine.ball_slot + 1}"
            )
            color = COLORS["GOOD"] if self.engine.last_win else COLORS["WARNING"]
            self._draw_instruction(surface, f"{outcome} — click anywhere for next round", color)

    def _draw_cup(self, surface: pygame.Surface, cx: int, y_bottom: int, slot_idx: int) -> None:
        """Draw one cup centered at `cx` with its rim at `y_bottom`."""
        half_w = self.CUP_WIDTH // 2
        top_half_w = half_w - 22
        y_top = y_bottom - self.CUP_HEIGHT

        points = [
            (cx - top_half_w, y_top),
            (cx + top_half_w, y_top),
            (cx + half_w, y_bottom),
            (cx - half_w, y_bottom),
        ]
        pygame.draw.polygon(surface, COLORS["CUP_FACE"], points)
        pygame.draw.polygon(surface, COLORS["AXIS"], points, 2)

        # Rim ellipse at bottom of cup
        rim_rect = pygame.Rect(cx - half_w, y_bottom - 12, self.CUP_WIDTH, 22)
        pygame.draw.ellipse(surface, COLORS["CUP_BASE"], rim_rect)
        pygame.draw.ellipse(surface, COLORS["AXIS"], rim_rect, 2)

        # Highlight guessed cup during REVEAL
        if self.engine.state == GameState.REVEAL and slot_idx == self.engine.player_guess:
            border_color = COLORS["GOOD"] if self.engine.last_win else COLORS["WARNING"]
            pygame.draw.polygon(surface, border_color, points, 3)

    def _draw_explanation(self, surface: pygame.Surface) -> None:
        """Draw the explanation of theoretical vs empirical probability."""
        font = self.font_label
        x, y = 80, 112

        pygame.draw.line(surface, (180, 180, 180), (x, y), (x + 48, y), 2)
        line = font.render("Theoretical probability = 1/3 ≈ 33.3%", True, COLORS["TEXT_SECONDARY"])
        surface.blit(line, (x + 58, y - 10))

        total = self.engine.wins + self.engine.losses
        if total > 0:
            rate = self.engine.get_win_rate()
            text = f"Empirical frequency = {self.engine.wins}/{total} ≈ {rate * 100:.1f}%"
            if abs(rate - 1 / 3) <= 0.05:
                color = COLORS["GOOD"]
            elif rate > 1 / 3:
                color = COLORS["SERIES_1"]
            else:
                color = COLORS["SERIES_2"]
            emp = font.render(text, True, color)
            surface.blit(emp, (x, y + 24))

    def _draw_score(self, surface: pygame.Surface) -> None:
        """Draw the win/loss score."""
        font = self.font_huge
        cx = WINDOW_WIDTH // 2
        y = 510

        wins_text = font.render(f"W: {self.engine.wins}", True, COLORS["GOOD"])
        losses_text = font.render(f"L: {self.engine.losses}", True, COLORS["WARNING"])
        surface.blit(wins_text, wins_text.get_rect(midright=(cx - 30, y + 15)))
        surface.blit(losses_text, losses_text.get_rect(midleft=(cx + 30, y + 15)))

    def _draw_instruction(
        self, surface: pygame.Surface, text: str, color: tuple = (25, 25, 25)
    ) -> None:
        """Draw instruction text at the bottom."""
        rendered = self.font_label.render(text, True, color)
        surface.blit(rendered, rendered.get_rect(midtop=(WINDOW_WIDTH // 2, 585)))


class SimulateScreen:
    """Monte Carlo simulation screen."""

    _OPTIONS: List[Tuple[str, int]] = [
        ("1,000", 1_000),
        ("10,000", 10_000),
        ("100,000", 100_000),
    ]

    def __init__(
        self,
        engine: "GameEngine",
        font_title: pygame.font.Font,
        font_huge: pygame.font.Font,
        font_label: pygame.font.Font,
    ):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.runner: Optional[MonteCarloRunner] = None
        self.n_rounds = 10_000

        self.button_rects: List[pygame.Rect] = []
        self._setup_button_rects()

    def _setup_button_rects(self) -> None:
        """Initialize button positions for hit detection and rendering."""
        x = 100
        y = 108
        self.button_rects = []
        for _ in self._OPTIONS:
            self.button_rects.append(pygame.Rect(x, y, 120, 34))
            x += 136

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events - check for button clicks."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for (_, rounds), rect in zip(self._OPTIONS, self.button_rects):
                if rect.collidepoint(event.pos):
                    self.start_simulation(rounds)
                    return

    def start_simulation(self, n_rounds: int) -> None:
        """Start a new fair Monte Carlo simulation."""
        self.n_rounds = n_rounds
        config = MonteCarloConfig(
            total_rounds=n_rounds,
            batch_size=500,
            block_size=25,
        )
        self.runner = MonteCarloRunner(config)

    def step(self, rng: np.random.Generator) -> bool:
        """Run one batch. Returns True if complete."""
        if self.runner is None:
            return True
        return self.runner.step(rng)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the SIMULATE screen."""
        title = self.font_title.render("SIMULATE – Monte Carlo Method", True, COLORS["TEXT_PRIMARY"])
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 64))

        self._draw_buttons(surface)

        if self.runner is None:
            self._draw_prompt(surface)
            return

        self._draw_chart(surface)
        self._draw_footer(surface)

    def _draw_buttons(self, surface: pygame.Surface) -> None:
        """Draw simulation control buttons."""
        run_label = self.font_label.render("Rounds:", True, COLORS["TEXT_SECONDARY"])
        surface.blit(run_label, (100, 84))

        for (label, rounds), rect in zip(self._OPTIONS, self.button_rects):
            is_active = self.runner is not None and self.n_rounds == rounds
            fill = COLORS["SELECTED_TAB"] if is_active else COLORS["CUP_FACE"]
            text_color = COLORS["SURFACE"] if is_active else COLORS["TEXT_PRIMARY"]
            border = COLORS["SELECTED_TAB"] if is_active else COLORS["AXIS"]

            pygame.draw.rect(surface, fill, rect, 0, border_radius=6)
            pygame.draw.rect(surface, border, rect, 2, border_radius=6)
            text = self.font_label.render(label, True, text_color)
            surface.blit(text, text.get_rect(center=rect.center))

    def _draw_prompt(self, surface: pygame.Surface) -> None:
        """Draw prompt to start simulation."""
        prompt = self.font_label.render(
            "Click a round count above to run the Monte Carlo simulation",
            True,
            COLORS["TEXT_SECONDARY"],
        )
        surface.blit(prompt, prompt.get_rect(center=(WINDOW_WIDTH // 2, 360)))

    def _draw_chart(self, surface: pygame.Surface) -> None:
        """Draw convergence chart of running win proportion vs 1/3."""
        if not self.runner:
            return

        total = self.runner.config.total_rounds
        chart_rect = pygame.Rect(100, 160, 1080, 390)
        area = create_chart_area(0.0, float(total), 0.0, 1.0, chart_rect)

        x_ticks = [total * frac for frac in (0.0, 0.25, 0.5, 0.75, 1.0)]
        y_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
        draw_axes(surface, area, x_ticks, y_ticks, self.font_label)

        # Dashed theoretical 1/3 reference line
        p_start = area.data_to_screen(0.0, 1.0 / 3.0)
        p_end = area.data_to_screen(float(total), 1.0 / 3.0)
        draw_dashed_line(surface, COLORS["THEORETICAL_LINE"], p_start, p_end, width=2)

        theory_label = self.font_label.render("1/3 (33.33%)", True, COLORS["TEXT_SECONDARY"])
        surface.blit(theory_label, (p_end[0] - theory_label.get_width() - 8, p_end[1] - 24))

        props = self.runner.running_proportions
        if props:
            batch_size = self.runner.config.batch_size
            xs = [min(float((i + 1) * batch_size), float(total)) for i in range(len(props))]
            if len(xs) == 1:
                xs = [0.0, xs[0]]
                ys = [props[0], props[0]]
            else:
                ys = props
            draw_line_chart(surface, area, xs, ys, COLORS["SERIES_1"], 3)

    def _draw_footer(self, surface: pygame.Surface) -> None:
        """Draw progress bar and current/final win rate."""
        if not self.runner:
            return

        total = self.runner.config.total_rounds
        progress_rect = pygame.Rect(100, 588, 420, 28)
        bar_color = COLORS["GOOD"] if self.runner.is_done else COLORS["PROGRESS_FILL"]
        draw_progress_bar(
            surface,
            progress_rect,
            self.runner.progress,
            bar_color,
            COLORS["PROGRESS_BG"],
            (100, 100, 100),
        )

        rounds_label = self.font_label.render(
            f"{self.runner.rounds_done:,} / {total:,} rounds",
            True,
            COLORS["TEXT_SECONDARY"],
        )
        surface.blit(rounds_label, (100, 624))

        rate = self.runner.current_win_rate
        if self.runner.rounds_done > 0:
            se = math.sqrt(rate * (1.0 - rate) / self.runner.rounds_done)
            rate_str = f"Win rate: {rate * 100:.2f}% ± {se * 100:.2f}%"
        else:
            rate_str = "Win rate: 0.00%"

        rate_color = COLORS["GOOD"] if abs(rate - 1 / 3) < 0.03 else COLORS["WARNING"]
        rate_text = self.font_huge.render(rate_str, True, rate_color)
        surface.blit(rate_text, (580, 582))

        theory = self.font_label.render(
            "Theoretical: 33.33% (1/3) — Law of Large Numbers",
            True,
            COLORS["TEXT_SECONDARY"],
        )
        surface.blit(theory, (580, 624))


class DistributionsScreen:
    """Binomial distribution visualization screen."""

    def __init__(
        self,
        engine: "GameEngine",
        font_title: pygame.font.Font,
        font_huge: pygame.font.Font,
        font_label: pygame.font.Font,
    ):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.n = 100  # default number of trials
        self.p = 1.0 / 3.0

        self.btn_minus_rect = pygame.Rect(300, 108, 40, 32)
        self.btn_plus_rect = pygame.Rect(450, 108, 40, 32)
        self._cached_key: Optional[Tuple[int, float]] = None
        self._cached_stats: Optional[Dict[str, object]] = None

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events - +/- button clicks."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            step = 100 if (pygame.key.get_mods() & pygame.KMOD_SHIFT) else 10
            if self.btn_minus_rect.collidepoint(event.pos):
                self.n = max(10, self.n - step)
            elif self.btn_plus_rect.collidepoint(event.pos):
                self.n = min(10_000, self.n + step)

    def _get_stats(self) -> Dict[str, object]:
        key = (self.n, self.p)
        if self._cached_key != key or self._cached_stats is None:
            self._cached_stats = binomial_stats(self.n, self.p)
            self._cached_key = key
        return self._cached_stats

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the DISTRIBUTIONS screen."""
        title = self.font_title.render(
            "DISTRIBUTIONS – Binomial vs Normal", True, COLORS["TEXT_PRIMARY"]
        )
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 64))

        self._draw_controls(surface)
        self._draw_charts(surface)

    def _draw_controls(self, surface: pygame.Surface) -> None:
        """Draw N input controls."""
        label = self.font_label.render("Number of trials (N):", True, COLORS["TEXT_SECONDARY"])
        surface.blit(label, label.get_rect(midleft=(100, 124)))

        # - button
        pygame.draw.rect(surface, COLORS["CUP_FACE"], self.btn_minus_rect, 0, border_radius=4)
        pygame.draw.rect(surface, COLORS["AXIS"], self.btn_minus_rect, 2, border_radius=4)
        minus_op = self.font_label.render("-", True, COLORS["TEXT_PRIMARY"])
        surface.blit(minus_op, minus_op.get_rect(center=self.btn_minus_rect.center))

        # N display centered between - and +
        n_text = self.font_huge.render(str(self.n), True, COLORS["TEXT_PRIMARY"])
        n_center_x = (self.btn_minus_rect.right + self.btn_plus_rect.left) // 2
        surface.blit(n_text, n_text.get_rect(center=(n_center_x, 124)))

        # + button
        pygame.draw.rect(surface, COLORS["CUP_FACE"], self.btn_plus_rect, 0, border_radius=4)
        pygame.draw.rect(surface, COLORS["AXIS"], self.btn_plus_rect, 2, border_radius=4)
        plus_op = self.font_label.render("+", True, COLORS["TEXT_PRIMARY"])
        surface.blit(plus_op, plus_op.get_rect(center=self.btn_plus_rect.center))

        hint = self.font_label.render("(Shift+click for ±100)", True, COLORS["TEXT_SECONDARY"])
        surface.blit(hint, hint.get_rect(midleft=(self.btn_plus_rect.right + 16, 124)))

    def _draw_charts(self, surface: pygame.Surface) -> None:
        """Draw binomial PMF and normal approximation charts."""
        stats = self._get_stats()
        mean: float = stats["mean"]  # type: ignore[assignment]
        std: float = stats["std"]  # type: ignore[assignment]
        pmf: List[float] = stats["pmf"]  # type: ignore[assignment]
        normal_xs = stats["normal_xs"]
        normal_ys = stats["normal_ys"]

        pmf_max = max(pmf) if pmf else 1.0
        normal_max = float(max(normal_ys)) if len(normal_ys) > 0 else 1.0
        scale_factor = pmf_max / normal_max if normal_max > 0 else 1.0
        scaled_normal_ys = [float(y) * scale_factor for y in normal_ys]

        y_top = pmf_max * 1.2 if pmf_max > 0 else 1.0
        chart_rect = pygame.Rect(100, 155, 1080, 415)
        area = create_chart_area(0.0, float(self.n), 0.0, y_top, chart_rect)

        x_step = max(1, self.n // 10)
        x_ticks = [float(v) for v in range(0, self.n + 1, x_step)]
        y_ticks = [y_top * frac for frac in (0.0, 0.25, 0.5, 0.75, 1.0)]
        draw_axes(surface, area, x_ticks, y_ticks, self.font_label)

        # Shaded 68-95-99.7 rule bands (behind bars and curve)
        self._draw_probability_bands(surface, area, mean, std)

        # Batched bar chart for visible PMF entries
        threshold = pmf_max * 1e-4
        xs_bars = [float(k) for k, v in enumerate(pmf) if v > threshold]
        heights = [pmf[int(k)] for k in xs_bars]
        draw_bar_chart(
            surface, area, xs_bars, heights, COLORS["HISTOGRAM_BAR"], 1.0, COLORS["SURFACE"]
        )

        # Normal approximation overlay (open polyline)
        if len(normal_xs) > 1:
            draw_line_chart(
                surface, area, [float(x) for x in normal_xs], scaled_normal_ys,
                COLORS["NORMAL_OVERLAY"], 2
            )

        self._draw_stats(surface, mean, std)

    def _draw_probability_bands(
        self, surface: pygame.Surface, area: ChartArea, mean: float, std: float
    ) -> None:
        """Draw shaded 68-95-99.7 probability bands from widest to narrowest."""
        bands = [
            (mean - 3 * std, mean + 3 * std, (255, 144, 144, 55), "99.7% (±3σ)", 2),
            (mean - 2 * std, mean + 2 * std, (255, 220, 100, 65), "95% (±2σ)", 1),
            (mean - std, mean + std, (120, 230, 120, 75), "68% (±1σ)", 0),
        ]

        y1, y2 = area.plot_rect.top, area.plot_rect.bottom
        for x1, x2, color, label, row in bands:
            x1 = max(x1, area.x_min)
            x2 = min(x2, area.x_max)
            if x1 >= x2:
                continue

            x1_px, _ = area.data_to_screen(x1, 0)
            x2_px, _ = area.data_to_screen(x2, 0)
            width = max(1, x2_px - x1_px)
            height = max(1, y2 - y1)

            s = pygame.Surface((width, height), pygame.SRCALPHA)
            s.fill(color)
            surface.blit(s, (x1_px, y1))

            text = self.font_label.render(label, True, (90, 90, 90))
            surface.blit(text, (area.plot_rect.right - text.get_width() - 8, y1 + 8 + row * 22))

    def _draw_stats(self, surface: pygame.Surface, mean: float, std: float) -> None:
        """Draw statistical summary."""
        info_y = 610

        ev_text = self.font_label.render(
            f"Expected value (μ) = {mean:.2f}", True, COLORS["TEXT_PRIMARY"]
        )
        surface.blit(ev_text, (100, info_y))

        sd_text = self.font_label.render(
            f"Standard deviation (σ) = {std:.2f}", True, COLORS["TEXT_PRIMARY"]
        )
        surface.blit(sd_text, (400, info_y))

        var_text = self.font_label.render(
            f"Variance (σ²) = {std ** 2:.2f}", True, COLORS["TEXT_PRIMARY"]
        )
        surface.blit(var_text, (730, info_y))

        rule_text = self.font_label.render(
            "68–95–99.7 rule: μ±σ, μ±2σ, μ±3σ contain ~68%, 95%, 99.7% of probability",
            True,
            COLORS["TEXT_SECONDARY"],
        )
        surface.blit(rule_text, (100, info_y + 32))
