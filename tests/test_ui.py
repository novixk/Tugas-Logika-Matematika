"""Headless pygame smoke tests for main.py, screens.py, charts.py, and widgets.py."""
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from charts import (
    create_chart_area,
    draw_axes,
    draw_dashed_line,
    draw_histogram,
    draw_line_chart,
    draw_number_label,
    draw_slider,
    draw_vertical_progress_bar,
)
from engine import CUP_X, GameState
from main import App
from widgets import Label, ProgressBar, Slider, TextInput


class TestAppAndScreens:
    def test_play_screen_full_round_draw_and_events(self):
        app = App(seed=42)
        try:
            # Draw in SHOW
            assert app.engine.state == GameState.SHOW
            app.draw()

            # Advance into SHUFFLING and draw
            app.update(1.1)
            assert app.engine.state == GameState.SHUFFLING
            app.draw()

            # Finish shuffle -> GUESS
            for _ in range(200):
                app.update(1 / 60)
                if app.engine.state == GameState.GUESS:
                    break
            assert app.engine.state == GameState.GUESS
            app.draw()

            # Click cup 0 in play area
            click = pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (CUP_X[0], 380)}
            )
            app.play_screen.handle_event(click)
            assert app.engine.state == GameState.REVEAL
            app.draw()

            # Click to start next round
            app.play_screen.handle_event(click)
            assert app.engine.state == GameState.SHOW
        finally:
            pygame.quit()

    def test_simulate_screen_runs_and_draws_without_error(self):
        app = App(seed=42)
        try:
            app.current_screen = 1
            app.tab_widget.select(1)
            app.draw()  # initial prompt

            # Click first simulation button (1,000 rounds)
            btn_rect = app.simulate_screen.button_rects[0]
            click = pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": btn_rect.center}
            )
            app.simulate_screen.handle_event(click)
            assert app.simulate_screen.runner is not None

            # Step one batch and draw mid-run
            app.update(1 / 60)
            app.draw()

            # Finish remaining batches and draw final state
            while not app.simulate_screen.runner.is_done:
                app.update(1 / 60)
            assert app.simulate_screen.runner.rounds_done == 1_000
            app.draw()
        finally:
            pygame.quit()

    def test_distributions_screen_draws_including_n_10000(self):
        app = App(seed=42)
        try:
            app.current_screen = 2
            app.tab_widget.select(2)
            app.draw()

            # Click + and - buttons
            plus_click = pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": app.distributions_screen.btn_plus_rect.center}
            )
            app.distributions_screen.handle_event(plus_click)
            assert app.distributions_screen.n == 110
            app.draw()

            # Stress-test max N = 10,000
            app.distributions_screen.n = 10_000
            app.draw()
        finally:
            pygame.quit()

    def test_seed_input_blocks_number_hotkeys_and_updates_all_screens(self):
        app = App(seed=42)
        try:
            # Activate seed input
            pygame.event.post(
                pygame.event.Event(
                    pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": app.seed_input.rect.center}
                )
            )
            # Type '123' + Enter while on Play tab (index 0)
            for ch, key in [("1", pygame.K_1), ("2", pygame.K_2), ("3", pygame.K_3)]:
                pygame.event.post(
                    pygame.event.Event(pygame.KEYDOWN, {"key": key, "unicode": ch})
                )
            app.handle_events()
            assert app.current_screen == 0  # '2'/'3' did NOT switch tabs

            # Submit seed
            app.seed_input.set_text("999")
            app._on_seed_change("999")
            assert app.seed == 999
            assert app.play_screen.engine is app.engine
            assert app.simulate_screen.engine is app.engine
            assert app.distributions_screen.engine is app.engine
        finally:
            pygame.quit()


class TestChartsAndWidgets:
    def test_charts_helpers_draw_cleanly(self):
        pygame.init()
        try:
            surface = pygame.Surface((400, 300))
            font = pygame.font.SysFont(None, 16)
            area = create_chart_area(0.0, 100.0, 0.0, 1.0, pygame.Rect(20, 20, 360, 240))
            draw_axes(surface, area, [0.0, 50.0, 100.0], [0.0, 0.5, 1.0], font)
            draw_dashed_line(surface, (150, 150, 150), (20, 100), (360, 100))
            draw_line_chart(surface, area, [0.0, 50.0, 100.0], [0.2, 0.8, 0.3], (37, 125, 224))
            draw_histogram(surface, area, [10.0, 50.0, 90.0], [0.2, 0.6, 0.3], 1.0, (100, 149, 237))
            draw_vertical_progress_bar(surface, pygame.Rect(10, 10, 20, 100), 0.5)
            draw_slider(surface, pygame.Rect(40, 260, 200, 20), 0.5)
            draw_number_label(surface, "33.3%", (200, 40), font, bg_color=(255, 255, 255))
        finally:
            pygame.quit()

    def test_widgets_draw_and_events(self):
        pygame.init()
        try:
            surface = pygame.Surface((400, 300))
            font = pygame.font.SysFont(None, 18)

            seen = []
            slider = Slider(pygame.Rect(40, 50, 200, 20), 0.0, 1.0, 0.25, callback=seen.append)
            slider.handle_event(
                pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (140, 60)})
            )
            slider.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (140, 60)}))
            slider.draw(surface)
            assert seen and abs(slider.value - 0.5) < 0.05

            pb = ProgressBar(pygame.Rect(40, 100, 200, 24))
            pb.draw(surface, 0.75, "75%")

            ti = TextInput(pygame.Rect(40, 140, 150, 30), font, placeholder="seed")
            ti.set_text("42")
            ti.active = True
            ti.draw(surface)

            for anchor in ("topleft", "midtop", "topcenter", "center", "bottomright"):
                lbl = Label("hello", (200, 200), font, anchor=anchor)
                lbl.draw(surface)
        finally:
            pygame.quit()
