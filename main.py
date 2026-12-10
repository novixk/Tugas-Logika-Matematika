#!/usr/bin/env python3
"""
3 Cups 1 Ball Simulator - Educational Probability Application

A pygame-based educational simulator that teaches probability, statistics,
and distributions through interactive play and Monte Carlo simulation.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pygame

from constants import COLORS, FONT_SIZES, FPS, WINDOW_HEIGHT, WINDOW_WIDTH
from engine import GameEngine
from screens import DistributionsScreen, PlayScreen, SimulateScreen
from widgets import TabWidget, TextInput


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="3 Cups 1 Ball Educational Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible simulations (default: random)",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Run in fullscreen mode",
    )
    return parser.parse_args()


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a seeded or random numpy Generator."""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(seed)


class App:
    """Main application class."""

    def __init__(self, seed: int | None = None, fullscreen: bool = False):
        pygame.init()
        pygame.display.set_caption("3 Cups 1 Ball - Educational Probability Simulator")

        self.flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), self.flags)

        if fullscreen:
            info = pygame.display.Info()
            self.screen = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )

        self.clock = pygame.time.Clock()

        self.seed = seed
        self.rng = make_rng(seed)

        # Fonts
        self.font_title = pygame.font.SysFont(None, FONT_SIZES["TITLE"] + 10)
        self.font_huge = pygame.font.SysFont(None, FONT_SIZES["HERO"])
        self.font_label = pygame.font.SysFont(None, FONT_SIZES["LABEL"])
        self.font_small = pygame.font.SysFont(None, FONT_SIZES["SMALL"])
        self.font_axis = pygame.font.SysFont(None, FONT_SIZES["AXIS_TICK"])

        # Game engine (shared state for screens)
        self.engine = GameEngine(self.rng)

        # Screens
        self.play_screen = PlayScreen(
            self.engine, self.font_title, self.font_huge, self.font_label
        )
        self.simulate_screen = SimulateScreen(
            self.engine, self.font_title, self.font_huge, self.font_label
        )
        self.distributions_screen = DistributionsScreen(
            self.engine, self.font_title, self.font_huge, self.font_label
        )

        # Current screen (0=play, 1=simulate, 2=distributions)
        self.current_screen = 0

        self.tab_widget = TabWidget(
            ["PLAY", "SIMULATE", "DISTRIBUTIONS"],
            selected_index=0,
            callback=self._on_tab_change,
        )

        self.seed_input = TextInput(
            pygame.Rect(WINDOW_WIDTH - 170, 14, 130, 32),
            self.font_small,
            placeholder="Enter seed",
            callback=self._on_seed_change,
        )
        if self.seed is not None:
            self.seed_input.set_text(str(self.seed))

        self.seed_display: pygame.Surface
        self._update_seed_display()

        self.running = True
        self.last_update_time = pygame.time.get_ticks()

        self.engine.start_round()

    def _on_tab_change(self, index: int) -> None:
        """Handle tab change."""
        self.current_screen = index

    def _on_seed_change(self, text: str) -> None:
        """Handle seed input change."""
        try:
            new_seed = int(text)
            self.seed = new_seed
            self.seed_input.set_text(str(new_seed))
            self._reset_with_seed(new_seed)
            self._update_seed_display()
        except ValueError:
            self.seed_input.set_text(str(self.seed) if self.seed is not None else "")

    def _reset_with_seed(self, seed: int) -> None:
        """Reset all game state with a new seed."""
        self.rng = make_rng(seed)
        self.engine = GameEngine(self.rng)
        self.play_screen.engine = self.engine
        self.simulate_screen.engine = self.engine
        self.distributions_screen.engine = self.engine

        self.simulate_screen.runner = None
        self.distributions_screen.n = 100

        self.engine.start_round()

    def _update_seed_display(self) -> None:
        """Update seed display text."""
        seed_label = str(self.seed) if self.seed is not None else "random"
        self.seed_display = self.font_small.render(
            f"Seed: {seed_label}", True, COLORS["TEXT_SECONDARY"]
        )

    def handle_events(self) -> None:
        """Handle pygame events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                    return

                if not self.seed_input.active:
                    if event.key == pygame.K_1:
                        self.current_screen = 0
                        self.tab_widget.select(0)
                    elif event.key == pygame.K_2:
                        self.current_screen = 1
                        self.tab_widget.select(1)
                    elif event.key == pygame.K_3:
                        self.current_screen = 2
                        self.tab_widget.select(2)

            self.seed_input.handle_event(event)
            self.tab_widget.handle_event(event)

            if self.current_screen == 0:
                self.play_screen.handle_event(event)
            elif self.current_screen == 1:
                self.simulate_screen.handle_event(event)
            elif self.current_screen == 2:
                self.distributions_screen.handle_event(event)

    def update(self, dt: float) -> None:
        """Update game state."""
        if self.current_screen == 0:
            self.play_screen.update(dt)
        elif self.current_screen == 1:
            if self.simulate_screen.runner and not self.simulate_screen.runner.is_done:
                self.simulate_screen.step(self.rng)

    def draw(self) -> None:
        """Draw everything."""
        self.screen.fill(COLORS["SURFACE"])

        self.tab_widget.draw(self.screen)
        seed_rect = self.seed_display.get_rect(midright=(WINDOW_WIDTH - 180, 30))
        self.screen.blit(self.seed_display, seed_rect)
        self.seed_input.draw(self.screen)

        if self.current_screen == 0:
            self.play_screen.draw(self.screen)
        elif self.current_screen == 1:
            self.simulate_screen.draw(self.screen)
        elif self.current_screen == 2:
            self.distributions_screen.draw(self.screen)

        pygame.display.flip()

    def run(self) -> None:
        """Main loop."""
        while self.running:
            now = pygame.time.get_ticks()
            dt = min((now - self.last_update_time) / 1000.0, 0.1)
            self.last_update_time = now

            self.handle_events()
            self.update(dt)
            self.draw()

            self.clock.tick(FPS)

        pygame.quit()


def main() -> int:
    """Entry point."""
    args = parse_args()
    app = App(seed=args.seed, fullscreen=args.fullscreen)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
