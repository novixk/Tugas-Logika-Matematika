"""
Screen classes for the three main views: Play, Simulate, Distributions.
"""
from __future__ import annotations
import math
import pygame
import numpy as np
from typing import Optional, TYPE_CHECKING
from dataclasses import dataclass

from constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT, MARGINS, COLORS, FONT_SIZES,
    SCREEN_REGIONS, CUP_RADIUS, SLIDER_HEIGHT
)
from charts import (
    ChartArea, draw_axes, draw_line_chart, draw_bar_chart, draw_progress_bar,
    draw_histogram, create_chart_area
)

if TYPE_CHECKING:
    from engine import GameEngine
    from stats import MonteCarloRunner

from engine import GameState


class PlayScreen:
    """Interactive 3 cups game screen."""

    def __init__(self, engine: "GameEngine", font_title: pygame.font.Font,
                 font_huge: pygame.font.Font, font_label: pygame.font.Font):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.bias_value = 0.0  # 0 = fair, 1 = maximally biased
        self.show_explanation = True

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events for this screen."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            # Check if clicked on a cup during GUESS state
            if self.engine.state.name == "GUESS":
                mouse_x = event.pos[0]
                # Cups are centered at x=320, 640, 960
                for cup_idx, cup_x in enumerate([320, 640, 960]):
                    if abs(mouse_x - cup_x) < 120:  # click within cup radius
                        self.engine.handle_guess(cup_idx)
                        break
            elif self.engine.state.name == "REVEAL":
                # Click anywhere to start the next round
                self.engine.next_round()

    def update(self, dt: float) -> None:
        """Update game state."""
        self.engine.update(dt)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the PLAY screen."""
        regions = SCREEN_REGIONS["PLAY"]

        # Title
        title = self.font_title.render("PLAY – 3 Cups 1 Ball", True, COLORS["TEXT_PRIMARY"])
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 20))

        # Explanation box
        if self.show_explanation:
            self._draw_explanation(surface)

        # Draw cups
        cup_centers = [320, 640, 960]
        ball_cups = []
        if self.engine.ball_visible:
            # Ball only shown in SHOW and REVEAL (hidden during SHUFFLING/GUESS)
            ball_cups = [self.engine.ball_screen_slot()]

        # Draw cups as ellipses (pygame doesn't have true 3D cups, so we use simple shapes)
        for i, cx in enumerate(cup_centers):
            # Draw cup base (rectangle)
            y_base = 500
            cup_color = COLORS["CUP_FACE"]
            pygame.draw.rect(
                surface, cup_color,
                (cx - 80, y_base, 160, 40),
                0, border_radius=6
            )

            # Draw cup top (ellipse)
            ellipse_rect = pygame.Rect(cx - 100, 400, 200, 120)
            pygame.draw.ellipse(surface, cup_color, ellipse_rect, 0)
            pygame.draw.ellipse(surface, COLORS["AXIS"], ellipse_rect, 2)

            # Draw ball if it's on/under this cup
            if i in ball_cups:
                ball_y = 460  # ball inside cup
                pygame.draw.circle(surface, COLORS["BALL"], (cx, ball_y), 25)
                # Ball highlight
                pygame.draw.circle(surface, (255, 230, 0), (cx - 5, ball_y - 5), 8)
            else:
                # Draw ball hidden under a cup (small dot at cup center)
                if self.engine.state.name == "SHOW":
                    pygame.draw.circle(surface, COLORS["BALL"], (cx, 440), 8)

        # Score tally
        self._draw_score(surface)

        # Dealer bias slider
        self._draw_bias_slider(surface)

        # Instruction
        if self.engine.state == GameState.SHOW:
            self._draw_instruction(surface, "Wait for shuffle...")
        elif self.engine.state == GameState.SHUFFLING:
            self._draw_instruction(surface, "Shuffling...")
        elif self.engine.state == GameState.GUESS:
            self._draw_instruction(surface, "Click a cup to guess!", COLORS["GOOD"])
        elif self.engine.state == GameState.REVEAL:
            outcome = "CORRECT!" if self.engine.last_win else "WRONG! Ball was under cup " + str(self.engine.ball_slot + 1)
            color = COLORS["GOOD"] if self.engine.last_win else COLORS["WARNING"]
            self._draw_instruction(surface, outcome + " — click for next round", color)

    def _draw_explanation(self, surface: pygame.Surface) -> None:
        """Draw the explanation of theoretical vs empirical probability."""

        font = self.font_label
        x, y = 60, 70

        # Theoretical probability (always 1/3 for this game)
        pygame.draw.line(surface, (180, 180, 180), (60, y), (120, y), 2)
        line = font.render("Theoretical probability = 1/3 ≈ 33.3%", True, (100, 100, 100))
        surface.blit(line, (130, y - 12))

        # Empirical frequency update
        if self.engine.wins + self.engine.losses > 0:
            y += 30
            rate = self.engine.get_win_rate()
            text = f"Empirical frequency = {self.engine.wins}/{self.engine.wins + self.engine.losses} ≈ {rate*100:.1f}%"
            color = COLORS["SERIES_1"] if rate > 0.33 - 0.05 else COLORS["SERIES_2"] if rate < 0.33 + 0.05 else COLORS["TEXT_PRIMARY"]
            emp = font.render(text, True, color)
            surface.blit(emp, (60, y))

    def _draw_score(self, surface: pygame.Surface) -> None:
        """Draw the win/loss score."""
        font = self.font_huge
        x = WINDOW_WIDTH // 2
        y = 550

        total = self.engine.wins + self.engine.losses

        # Wins
        wins_text = font.render(f"W: {self.engine.wins}", True, COLORS["GOOD"])
        surface.blit(wins_text, (x - 150, y))

        # Losses
        losses_text = font.render(f"L: {self.engine.losses}", True, COLORS["WARNING"])
        surface.blit(losses_text, (x + 50, y))

    def _draw_bias_slider(self, surface: pygame.Surface) -> None:
        """Draw the dealer bias slider."""
        from constants import SLIDER_THUMB_SIZE

        font = self.font_label
        x = 200
        y = 650

        # Label
        label = font.render("Dealer bias (probability distribution)", True, COLORS["TEXT_SECONDARY"])
        surface.blit(label, (x, y - 25))

        # Slider track
        slider_width = 400
        pygame.draw.line(surface, COLORS["AXIS"], (x, y), (x + slider_width, y), 4)
        pygame.draw.line(surface, COLORS["AXIS"], (x, y - 15), (x, y + 15), 2)
        pygame.draw.line(surface, COLORS["AXIS"], (x + slider_width, y - 15), (x + slider_width, y + 15), 2)

        # Thumb position
        # 0.0 = fair, 1.0 = biased
        thumb_x = x + int(slider_width * self.bias_value)

        # Draw thumb with value indicator
        pygame.draw.circle(surface, COLORS["SERIES_1"], (thumb_x, y), 12)
        pygame.draw.circle(surface, COLORS["AXIS"], (thumb_x, y), 12, 2)

        # Value label
        if self.bias_value < 0.01:
            val_text = font.render("Fair: P(cup) = [1/3, 1/3, 1/3]", True, COLORS["TEXT_PRIMARY"])
        else:
            p = 1/3 + self.bias_value * 0.4  # biased towards cup 0
            p0 = p
            p_rest = (1 - p) / 2
            val_text = font.render(f"Biased: P(cup) = [{p0:.2f}, {p_rest:.2f}, {p_rest:.2f}]", True, COLORS["TEXT_PRIMARY"])
        surface.blit(val_text, (x, y + 30))

    def _draw_instruction(self, surface: pygame.Surface, text: str,
                          color: tuple = (25, 25, 25)) -> None:
        """Draw instruction text at the bottom."""
        font = self.font_label
        rendered = font.render(text, True, color)
        surface.blit(rendered, ((WINDOW_WIDTH - rendered.get_width()) // 2, 620))

    def set_bias(self, value: float) -> None:
        """Set dealer bias (0.0 = fair, 1.0 = biased)."""
        self.bias_value = max(0.0, min(1.0, value))
        # Update engine's dealer probabilities
        if self.bias_value < 0.01:
            self.engine.dealer_probs = np.array([1/3, 1/3, 1/3])
        else:
            p0 = 1/3 + self.bias_value * 0.4
            p_rest = (1 - p0) / 2
            self.engine.dealer_probs = np.array([p0, p_rest, p_rest])


class SimulateScreen:
    """Monte Carlo simulation screen."""

    def __init__(self, engine: "GameEngine", font_title: pygame.font.Font,
                 font_huge: pygame.font.Font, font_label: pygame.font.Font):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.runner: Optional[MonteCarloRunner] = None
        self.n_rounds = 10000
        self.guesser_type = "uniform"  # "uniform" or "smart"

        # Button rectangles for hit detection
        self.button_rects = []
        self._setup_button_rects()

    def _setup_button_rects(self) -> None:
        """Initialize button positions for hit detection."""
        x = 200
        y = 70
        for label, val in [("1,000", 1000), ("10,000", 10000), ("100,000", 100000)]:
            btn = pygame.Rect(x, y, 120, 35)
            self.button_rects.append(btn)
            x += 135

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events - check for button clicks."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mouse_pos = event.pos
            for i, rect in enumerate(self.button_rects):
                if rect.collidepoint(mouse_pos):
                    # Button clicked - start appropriate simulation
                    if i == 0:
                        self.start_simulation(1000, "uniform")
                    elif i == 1:
                        self.start_simulation(10000, "uniform")
                    elif i == 2:
                        self.start_simulation(100000, "uniform")
                    return

    def start_simulation(self, n_rounds: int, guesser_type: str = "uniform") -> None:
        """Start a new simulation."""
        from stats import MonteCarloRunner, MonteCarloConfig

        self.n_rounds = n_rounds
        self.guesser_type = guesser_type

        # Create runner
        config = MonteCarloConfig(
            total_rounds=n_rounds,
            dealer_probs=self.engine.dealer_probs.copy(),
            batch_size=500,
            block_size=25
        )

        # Set guesser probs
        if guesser_type == "uniform":
            config.guesser_probs = None
        else:  # smart - always pick the most likely cup
            dealer_p = config.dealer_probs
            max_idx = np.argmax(dealer_p)
            guesser = np.zeros(3)
            guesser[max_idx] = 1.0
            config.guesser_probs = guesser

        self.runner = MonteCarloRunner(config)

    def step(self, rng: np.random.Generator) -> bool:
        """Run one batch. Returns True if complete."""
        if self.runner is None:
            return True
        return self.runner.step(rng)

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the SIMULATE screen."""
        regions = SCREEN_REGIONS["SIMULATE"]

        # Title
        title = self.font_title.render("SIMULATE – Monte Carlo Method", True, COLORS["TEXT_PRIMARY"])
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 20))

        # Simulation buttons
        self._draw_buttons(surface)

        if self.runner is None:
            self._draw_prompt(surface)
            return

        if self.runner.is_done:
            self._draw_results(surface)
        else:
            self._draw_running_chart(surface)

    def _draw_buttons(self, surface: pygame.Surface) -> None:
        """Draw simulation control buttons."""
        font = self.font_label
        x = 200
        y = 70

        # 1,000 button
        for label, val in [("1,000", 1000), ("10,000", 10000), ("100,000", 100000)]:
            btn = pygame.Rect(x, y, 120, 35)
            pygame.draw.rect(surface, COLORS["CUP_FACE"], btn)
            pygame.draw.rect(surface, COLORS["AXIS"], btn, 2)
            text = font.render(label, True, COLORS["TEXT_PRIMARY"])
            surface.blit(text, (x + 15, y + 10))

            x += 135

    def _draw_prompt(self, surface: pygame.Surface) -> None:
        """Draw prompt to start simulation."""
        font = self.font_label
        prompt = font.render("Click a button above to run simulation", True, COLORS["TEXT_SECONDARY"])
        surface.blit(prompt, ((WINDOW_WIDTH - prompt.get_width()) // 2, 500))

    def _draw_running_chart(self, surface: pygame.Surface) -> None:
        """Draw running win rate chart."""
        # Progress bar
        progress_height = 30
        progress_rect = pygame.Rect(200, 650, 400, progress_height)

        if self.runner:
            draw_progress_bar(surface, progress_rect, self.runner.progress,
                            COLORS["PROGRESS_FILL"], COLORS["PROGRESS_BG"],
                            (100, 100, 100))

            # Progress label
            label = self.font_label.render(f"{self.runner.rounds_done}/{self.runner.total_rounds} rounds",
                                          True, COLORS["TEXT_SECONDARY"])
            surface.blit(label, (200, 620))

        # Law of Large Numbers chart
        chart_rect = pygame.Rect(650, 150, 600, 400)
        area = create_chart_area(0, 1.0, 0, 1, chart_rect)

        draw_axes(surface, area, [], [], self.font_label)

        # Running proportions line
        if self.runner and self.runner.running_proportions:
            xs = [i / len(self.runner.running_proportions) for i in range(len(self.runner.running_proportions))]
            ys = self.runner.running_proportions

            # Draw theoretical 1/3 line
            theoretical = [(0, 1/3), (1, 1/3)]
            theoretical_px = [area.data_to_screen(x, y) for x, y in theoretical]
            pygame.draw.line(surface, (150, 150, 150), theoretical_px[0], theoretical_px[1], 2, dashes=([5], [5]))

            # Draw running proportion
            draw_line_chart(surface, area, xs, ys, COLORS["SERIES_1"], 3)

        # Current rate
        if self.runner:
            rate = self.runner.current_win_rate
            rate_text = self.font_huge.render(f"{rate*100:.2f}%", True,
                                             COLORS["GOOD"] if 0.30 < rate < 0.37 else COLORS["WARNING"])
            surface.blit(rate_text, (750, 580))

    def _draw_results(self, surface: pygame.Surface) -> None:
        """Draw final results after simulation completes."""
        if not self.runner:
            return

        regions = SCREEN_REGIONS["SIMULATE"]

        # Progress bar (complete)
        progress_rect = pygame.Rect(200, 650, 400, 30)
        draw_progress_bar(surface, progress_rect, 1.0, COLORS["GOOD"], COLORS["PROGRESS_BG"], (100, 100, 100))

        # Results
        rate = self.runner.current_win_rate
        se = math.sqrt(rate * (1 - rate) / self.runner.rounds_done) if self.runner.rounds_done > 0 else 0

        # Main win rate display
        rate_text = self.font_huge.render(f"{rate*100:.2f}% ± {se*100:.2f}%", True, COLORS["GOOD"])
        surface.blit(rate_text, (WINDOW_WIDTH // 2 - 100, 550))

        # Theoretical
        theory = self.font_label.render(f"Theoretical: 33.33% (1/3)", True, COLORS["TEXT_SECONDARY"])
        surface.blit(theory, (WINDOW_WIDTH // 2 - 80, 590))

        # Final chart
        self._draw_final_chart(surface)

    def _draw_final_chart(self, surface: pygame.Surface) -> None:
        """Draw final convergence chart."""
        chart_rect = pygame.Rect(100, 100, 1080, 450)
        area = create_chart_area(0, 1, 0, 1, chart_rect)

        draw_axes(surface, area, [], [], self.font_label)

        # Running proportions line
        if self.runner and self.runner.running_proportions:
            xs = [i / len(self.runner.running_proportions) for i in range(len(self.runner.running_proportions))]
            ys = self.runner.running_proportions
            draw_line_chart(surface, area, xs, ys, COLORS["SERIES_1"], 3)

        # Theoretical 1/3 line
        theoretical_px = [area.data_to_screen(0, 1/3), area.data_to_screen(1, 1/3)]
        pygame.draw.line(surface, (150, 150, 150), theoretical_px[0], theoretical_px[1], 2)

        # Label
        theory_label = self.font_label.render("1/3", True, (150, 150, 150))
        surface.blit(theory_label, (theoretical_px[0][0] + 5, theoretical_px[0][1] - 12))


class DistributionsScreen:
    """Binomial distribution visualization screen."""

    def __init__(self, engine: "GameEngine", font_title: pygame.font.Font,
                 font_huge: pygame.font.Font, font_label: pygame.font.Font):
        self.engine = engine
        self.font_title = font_title
        self.font_huge = font_huge
        self.font_label = font_label
        self.n = 100  # default number of trials
        self.p = 1/3  # default probability

        # Button rectangles for hit detection
        self.btn_minus_rect = pygame.Rect(250, 75, 40, 30)
        self.btn_plus_rect = pygame.Rect(300, 75, 40, 30)

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle events - +/- button clicks."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mouse_pos = event.pos
            if self.btn_minus_rect.collidepoint(mouse_pos):
                self.n = max(10, self.n - 10)  # minimum 10 trials
            elif self.btn_plus_rect.collidepoint(mouse_pos):
                self.n = min(10000, self.n + 10)  # maximum 10000 trials

    def draw(self, surface: pygame.Surface) -> None:
        """Draw the DISTRIBUTIONS screen."""
        regions = SCREEN_REGIONS["DISTRIBUTIONS"]

        # Title
        title = self.font_title.render("DISTRIBUTIONS – Binomial vs Normal", True, COLORS["TEXT_PRIMARY"])
        surface.blit(title, ((WINDOW_WIDTH - title.get_width()) // 2, 20))

        # N input area
        self._draw_controls(surface)

        # Draw charts
        self._draw_charts(surface)

    def _draw_controls(self, surface: pygame.Surface) -> None:
        """Draw N input controls."""
        x = 200
        y = 75  # adjusted to match button rects

        font = self.font_label

        # Label
        label = font.render("Number of trials (N):", True, COLORS["TEXT_SECONDARY"])
        surface.blit(label, (x, y - 10))

        # N value display (editable via +/- buttons)
        n_text = self.font_huge.render(str(self.n), True, COLORS["TEXT_PRIMARY"])
        surface.blit(n_text, (x + 180, y - 10))

        # - button
        pygame.draw.rect(surface, COLORS["CUP_FACE"], self.btn_minus_rect)
        pygame.draw.rect(surface, COLORS["AXIS"], self.btn_minus_rect, 2)
        op = self.font_label.render("-", True, COLORS["TEXT_PRIMARY"])
        surface.blit(op, (self.btn_minus_rect.x + 15, self.btn_minus_rect.y + 8))

        # + button
        pygame.draw.rect(surface, COLORS["CUP_FACE"], self.btn_plus_rect)
        pygame.draw.rect(surface, COLORS["AXIS"], self.btn_plus_rect, 2)
        op = self.font_label.render("+", True, COLORS["TEXT_PRIMARY"])
        surface.blit(op, (self.btn_plus_rect.x + 15, self.btn_plus_rect.y + 8))

    def _draw_charts(self, surface: pygame.Surface) -> None:
        """Draw binomial PMF and normal approximation charts."""
        from stats import binomial_stats

        # Get distribution statistics
        stats = binomial_stats(self.n, self.p)
        mean = stats["mean"]
        std = stats["std"]
        pmf = stats["pmf"]
        normal_xs = stats["normal_xs"]
        normal_ys = stats["normal_ys"]

        # Scale: normal PDF needs to be scaled to match PMF height
        # PMF max is at mode ≈ floor((n+1)*p) or ceil((n+1)*p)-1
        pmf_max = max(pmf)
        normal_max = max(normal_ys)
        scale_factor = pmf_max / normal_max if normal_max > 0 else 1.0
        scaled_normal_ys = [y * scale_factor for y in normal_ys]

        # Bar chart area
        chart_rect = pygame.Rect(100, 120, 1080, 450)
        area = create_chart_area(0, self.n, 0, pmf_max * 1.2, chart_rect)

        # Draw axes
        draw_axes(surface, area, list(range(0, self.n + 1, max(1, self.n // 10))),
                 [0, 0.1, 0.2, 0.3], self.font_label)

        # Bar chart
        for k in range(self.n + 1):
            if pmf[k] > 0:
                draw_bar_chart(surface, area, [k], [pmf[k]], COLORS["HISTOGRAM_BAR"],
                             1.0, COLORS["SURFACE"])

        # Normal approximation overlay
        if len(normal_xs) > 1:
            draw_line_chart(surface, area, normal_xs, scaled_normal_ys, COLORS["NORMAL_OVERLAY"], 2)

        # Shaded 68-95-99.7 rule bands
        self._draw_probability_bands(surface, area, mean, std, pmf_max)

        # Stats display
        self._draw_stats(surface, mean, std)

    def _draw_probability_bands(self, surface: pygame.Surface, area: ChartArea,
                                mean: float, std: float, pmf_max: float) -> None:
        """Draw shaded 68-95-99.7 probability bands."""
        # μ ± σ, μ ± 2σ, μ ± 3σ
        bands = [
            (mean - std, mean + std, (144, 255, 144, 100), "68%"),      # light green
            (mean - 2*std, mean + 2*std, (255, 255, 144, 100), "95%"),  # light yellow
            (mean - 3*std, mean + 3*std, (255, 144, 144, 100), "99.7%"), # light red
        ]

        for x1, x2, color, label in bands:
            if x1 < area.x_min:
                x1 = area.x_min
            if x2 > area.x_max:
                x2 = area.x_max
            if x1 >= x2:
                continue

            x1_px, _ = area.data_to_screen(x1, 0)
            x2_px, _ = area.data_to_screen(x2, 0)
            y1, y2 = area.plot_rect.top, area.plot_rect.bottom

            # Draw shaded rectangle
            rect = pygame.Rect(x1_px, y1, x2_px - x1_px, y2 - y1)
            s = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            s.fill(color)
            surface.blit(s, rect.topleft)

            # Label
            center = (x1_px + x2_px) // 2
            text = self.font_label.render(label, True, (100, 100, 100))
            surface.blit(text, (center - text.get_width() // 2, area.plot_rect.bottom + 10))

    def _draw_stats(self, surface: pygame.Surface, mean: float, std: float) -> None:
        """Draw statistical summary."""
        info_y = 600

        # Expected value (mean)
        ev_text = self.font_label.render(f"Expected value (μ) = {mean:.1f}", True, COLORS["TEXT_PRIMARY"])
        surface.blit(ev_text, (100, info_y))

        # Standard deviation
        sd_text = self.font_label.render(f"Standard deviation (σ) = {std:.2f}", True, COLORS["TEXT_PRIMARY"])
        surface.blit(sd_text, (300, info_y))

        # Variance
        var_text = self.font_label.render(f"Variance (σ²) = {std**2:.2f}", True, COLORS["TEXT_PRIMARY"])
        surface.blit(var_text, (550, info_y))

        # 68-95-99.7 rule
        rule_text = self.font_label.render("68–95–99.7 rule: μ±σ, μ±2σ, μ±3σ contain ~68%, 95%, 99.7% of probability",
                                          True, COLORS["TEXT_SECONDARY"])
        surface.blit(rule_text, (100, info_y + 30))