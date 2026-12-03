#!/usr/bin/env python3
"""
3 Cups 1 Ball Simulator - Educational Probability Application

A pygame-based educational simulator that teaches probability, statistics,
and distributions through interactive play and Monte Carlo simulation.
"""
from __future__ import annotations
import sys
import argparse
import math
import numpy as np
import pygame

from constants import (
    WINDOW_WIDTH, WINDOW_HEIGHT, FPS, COLORS, FONT_SIZES, MARGINS
)
from engine import GameEngine, GameState, make_shuffle_sequence, track_ball_through_swaps
from stats import MonteCarloRunner, MonteCarloConfig
from widgets import Button, TabWidget, TextInput
from screens import PlayScreen, SimulateScreen, DistributionsScreen


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="3 Cups 1 Ball Educational Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible simulations (default: random)"
    )
    parser.add_argument(
        "--fullscreen", action="store_true",
        help="Run in fullscreen mode"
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
        # Initialize pygame
        pygame.init()
        pygame.display.set_caption("3 Cups 1 Ball - Educational Probability Simulator")

        self.flags = pygame.FULLSCREEN if fullscreen else 0
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), self.flags)

        # Try to set fullscreen if requested
        if fullscreen:
            info = pygame.display.Info()
            self.screen = pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)

        self.clock = pygame.time.Clock()

        # Create RNG
        self.seed = seed
        self.rng = make_rng(seed)

        # Fonts
        self.font_title = pygame.font.SysFont(None, FONT_SIZES["TITLE"] + 10)
        self.font_huge = pygame.font.SysFont(None, FONT_SIZES["HERO"])
        self.font_label = pygame.font.SysFont(None, FONT_SIZES["LABEL"])
        self.font_small = pygame.font.SysFont(None, FONT_SIZES["SMALL"])
        self.font_axis = pygame.font.SysFont(None, FONT_SIZES["AXIS_TICK"])

        # Game engine (shared state for play screen)
        self.engine = GameEngine(self.rng)

        # Screens
        self.play_screen = PlayScreen(self.engine, self.font_title, self.font_huge, self.font_label)
        self.simulate_screen = SimulateScreen(self.engine, self.font_title, self.font_huge, self.font_label)
        self.distributions_screen = DistributionsScreen(self.engine, self.font_title, self.font_huge, self.font_label)

        # Current screen (0=play, 1=simulate, 2=distributions)
        self.current_screen = 0

        # Tab widget
        self.tab_widget = TabWidget(
            ["PLAY", "SIMULATE", "DISTRIBUTIONS"],
            selected_index=0,
            callback=self._on_tab_change
        )

        # Seed input
        self.seed_input = TextInput(
            pygame.Rect(WINDOW_WIDTH - 180, 10, 150, 30),
            self.font_small,
            placeholder=str(self.seed) if self.seed else "",
            callback=self._on_seed_change
        )

        # Seed display
        self.seed_display = self.font_small.render(f"Seed: {self.seed or 'random'}", True, COLORS["TEXT_SECONDARY"])

        # Running flag
        self.running = True

        # For animation timing
        self.last_update_time = pygame.time.get_ticks()

        # Start first round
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
            self.seed_input.set_text(str(self.seed) if self.seed else "")

    def _reset_with_seed(self, seed: int) -> None:
        """Reset all game state with a new seed."""
        self.rng = make_rng(seed)
        self.engine = GameEngine(self.rng)
        self.play_screen.engine = self.engine

        # Reset simulation
        self.simulate_screen.runner = None
        self.distributions_screen.n = 100

        # Start new round
        self.engine.start_round()

    def _update_seed_display(self) -> None:
        """Update seed display text."""
        self.seed_display = self.font_small.render(f"Seed: {self.seed}", True, COLORS["TEXT_SECONDARY"])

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

                # Tab switching via keys
                if event.key == pygame.K_1:
                    self.current_screen = 0
                    self.tab_widget.select(0)
                elif event.key == pygame.K_2:
                    self.current_screen = 1
                    self.tab_widget.select(1)
                elif event.key == pygame.K_3:
                    self.current_screen = 2
                    self.tab_widget.select(2)

            # Route events to widgets
            self.seed_input.handle_event(event)
            self.tab_widget.handle_event(event)

            # Route to current screen
            if self.current_screen == 0:
                self.play_screen.handle_event(event)
            elif self.current_screen == 1:
                self.simulate_screen.handle_event(event)
            elif self.current_screen == 2:
                self.distributions_screen.handle_event(event)

    def update(self, dt: float) -> None:
        """Update game state."""
        # Update screens
        if self.current_screen == 0:
            self.play_screen.update(dt)

        elif self.current_screen == 1:
            # Step simulation if running
            if self.simulate_screen.runner and not self.simulate_screen.runner.is_done:
                # Check if we should step (batch simulation)
                self.simulate_screen.step(self.rng)

    def draw(self) -> None:
        """Draw everything."""
        self.screen.fill(COLORS["SURFACE"])

        # Draw tabs and seed
        self.tab_widget.draw(self.screen)
        self.screen.blit(self.seed_display, (WINDOW_WIDTH - 170, 15))
        self.seed_input.draw(self.screen)

        # Draw current screen
        if self.current_screen == 0:
            self.play_screen.draw(self.screen)
        elif self.current_screen == 1:
            self.simulate_screen.draw(self.screen)
        elif self.current_screen == 2:
            self.distributions_screen.draw(self.screen)

        pygame.display.flip()

    def run(self) -> None:
        """Main loop."""
        # Pre-compute some values
        CUP_X = [320, 640, 960]  # cup centers

        while self.running:
            # Time handling
            now = pygame.time.get_ticks()
            dt = (now - self.last_update_time) / 1000.0
            self.last_update_time = now

            # Event handling
            self.handle_events()

            # Update
            self.update(dt)

            # Draw
            self.draw()

            # Cap framerate
            self.clock.tick(FPS)

        pygame.quit()


def main():
    """Entry point."""
    args = parse_args()

    # Create and run app
    app = App(seed=args.seed, fullscreen=args.fullscreen)
    app.run()

    return 0


if __name__ == "__main__":
    sys.exit(main())