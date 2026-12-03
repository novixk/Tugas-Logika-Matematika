"""
Chart drawing functions for pygame.
All charts are hand-drawn using pygame primitives — no matplotlib.
"""
from __future__ import annotations
import pygame
import numpy as np
from typing import List, Optional, Callable
from dataclasses import dataclass


@dataclass
class ChartArea:
    """Defines a chart's coordinate system and dimensions."""
    rect: pygame.Rect           # full area including margins
    plot_rect: pygame.Rect      # inner data region
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def data_to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Convert data coordinates to screen coordinates."""
        if self.x_max == self.x_min:
            sx = self.plot_rect.centerx
        else:
            sx = self.plot_rect.left + (x - self.x_min) / (self.x_max - self.x_min) * self.plot_rect.width

        if self.y_max == self.y_min:
            sy = self.plot_rect.centery
        else:
            sy = self.plot_rect.bottom - (y - self.y_min) / (self.y_max - self.y_min) * self.plot_rect.height

        return int(sx), int(sy)


def create_chart_area(
    x_min: float, x_max: float, y_min: float, y_max: float,
    rect: pygame.Rect,
    margin: int = 10
) -> ChartArea:
    """Factory to create a ChartArea with computed plot_rect."""
    return ChartArea(
        rect=rect,
        plot_rect=pygame.Rect(
            rect.x + margin,
            rect.y + margin,
            rect.width - 2 * margin,
            rect.height - 2 * margin
        ),
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max
    )


def draw_axes(
    surface: pygame.Surface,
    area: ChartArea,
    x_ticks: List[float],
    y_ticks: List[float],
    font: pygame.font.Font,
    color_axis: tuple = (194, 194, 194),
    color_grid: tuple = (231, 231, 231),
    color_text: tuple = (25, 25, 25)
) -> None:
    """Draw chart axes, grid lines, and tick labels."""
    plot = area.plot_rect

    # Draw grid lines (behind axis)
    for y_tick in y_ticks:
        if area.y_min <= y_tick <= area.y_max:
            _, sy = area.data_to_screen(area.x_min, y_tick)
            color = color_grid
            pygame.draw.line(surface, color, (plot.left, sy), (plot.right, sy), 1)

    for x_tick in x_ticks:
        if area.x_min <= x_tick <= area.x_max:
            sx, _ = area.data_to_screen(x_tick, area.y_min)
            color = color_grid
            pygame.draw.line(surface, color, (sx, plot.top), (sx, plot.bottom), 1)

    # Draw axes
    pygame.draw.line(surface, color_axis, (plot.left, plot.bottom), (plot.right, plot.bottom), 2)
    pygame.draw.line(surface, color_axis, (plot.left, plot.top), (plot.left, plot.bottom), 2)

    # Draw tick labels
    for x_tick in x_ticks:
        if area.x_min <= x_tick <= area.x_max:
            sx, _ = area.data_to_screen(x_tick, area.y_min)
            label = font.render(f"{x_tick:.1g}", True, color_text)
            label_rect = label.get_rect(midtop=(sx, plot.bottom + 4))
            surface.blit(label, label_rect)

    for y_tick in y_ticks:
        if area.y_min <= y_tick <= area.y_max:
            _, sy = area.data_to_screen(area.x_min, y_tick)
            label = font.render(f"{y_tick:.3f}", True, color_text)
            label_rect = label.get_rect(midright=(plot.left - 4, sy))
            surface.blit(label, label_rect)


def draw_line_chart(
    surface: pygame.Surface,
    area: ChartArea,
    xs: List[float],
    ys: List[float],
    color: tuple,
    width: int = 2
) -> None:
    """Draw a polyline connecting data points."""
    if len(xs) < 2:
        return

    points = [area.data_to_screen(x, y) for x, y in zip(xs, ys)]
    pygame.draw.polygon(surface, color, points, width)


def draw_polyline(
    surface: pygame.Surface,
    area: ChartArea,
    xs: List[float],
    ys: List[float],
    color: tuple,
    width: int = 2
) -> None:
    """Draw an open polyline connecting data points."""
    if len(xs) < 2:
        return

    points = [area.data_to_screen(x, y) for x, y in zip(xs, ys)]
    pygame.draw.lines(surface, color, False, points, width)


def draw_bar_chart(
    surface: pygame.Surface,
    area: ChartArea,
    xs: List[float],
    heights: List[float],
    color: tuple,
    bar_width_data: float,
    surface_color: tuple = (255, 255, 255)
) -> None:
    """
    Draw a bar chart with bars growing from baseline (y=0).

    Args:
        surface: pygame surface to draw on
        area: chart area with coordinate system
        xs: x positions of bar centers
        heights: bar heights (from baseline)
        color: fill color
        bar_width_data: width of each bar in data units
        surface_color: color of surface between bars (for separation)
    """
    if not heights:
        return

    for x, h in zip(xs, heights):
        # Convert to screen coordinates
        sx, sy_base = area.data_to_screen(x, 0)
        _, sy_top = area.data_to_screen(x, h)

        bar_width_px = (bar_width_data / (area.x_max - area.x_min)) * area.plot_rect.width
        x_left = sx - bar_width_px / 2
        x_right = sx + bar_width_px / 2

        # Draw bar fill
        if sy_top < sy_base:  # bar goes up from baseline
            rect = pygame.Rect(int(x_left), int(sy_top), int(bar_width_px), int(sy_base - sy_top))
            pygame.draw.rect(surface, color, rect, 0, border_radius=4)

            # Draw highlight (simplified)
            highlight_color = tuple(min(255, c + 30) for c in color)
            pygame.draw.rect(surface, highlight_color, rect, 1, border_radius=4)


def draw_histogram(
    surface: pygame.Surface,
    area: ChartArea,
    bin_centers: List[float],
    frequencies: List[float],
    y_max: float,
    color: tuple
) -> None:
    """Draw a histogram where heights are frequencies (density)."""
    bar_width = (area.x_max - area.x_min) / max(len(bin_centers) * 2, 1)

    for x, f in zip(bin_centers, frequencies):
        if f <= 0:
            continue
        # Scale height
        h = f / y_max * area.plot_rect.height if y_max > 0 else 0
        sx, _ = area.data_to_screen(x, 0)
        _, sy_top = area.data_to_screen(x, h)

        x_left = sx - bar_width / 2
        rect = pygame.Rect(int(x_left), int(sy_top), int(bar_width), int(area.plot_rect.height - sy_top))
        pygame.draw.rect(surface, color, rect, 0, border_radius=2)


def draw_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    progress: float,
    color_fill: tuple = (0, 150, 0),
    color_bg: tuple = (220, 220, 220),
    color_border: tuple = (100, 100, 100)
) -> None:
    """Draw a horizontal progress bar."""
    # Background
    bg_rect = rect.inflate(-2, -2)
    pygame.draw.rect(surface, color_bg, bg_rect, 0, border_radius=4)

    # Fill
    fill_width = int(bg_rect.width * progress)
    fill_rect = pygame.Rect(bg_rect.topleft, (fill_width, bg_rect.height))
    pygame.draw.rect(surface, color_fill, fill_rect, 0, border_radius=4)

    # Border
    pygame.draw.rect(surface, color_border, rect, 2, border_radius=6)


def draw_vertical_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    progress: float,
    color_fill: tuple = (0, 150, 0),
    color_bg: tuple = (220, 220, 220),
    color_border: tuple = (100, 100, 100)
) -> None:
    """Draw a vertical progress bar (fills upward)."""
    bg_rect = rect.inflate(-2, -2)
    pygame.draw.rect(surface, color_bg, bg_rect, 0, border_radius=4)

    fill_height = int(bg_rect.height * progress)
    fill_rect = pygame.Rect(bg_rect.topleft, (bg_rect.width, fill_height))
    pygame.draw.rect(surface, color_fill, fill_rect, 0, border_radius=4)

    pygame.draw.rect(surface, color_border, rect, 2, border_radius=6)


def draw_legend(
    surface: pygame.Surface,
    items: List[tuple[str, tuple, pygame.Rect]],
    font: pygame.font.Font,
    color_text: tuple = (25, 25, 25)
) -> None:
    """Draw a simple legend with colored squares and labels."""
    for i, (label, color, rect) in enumerate(items):
        # Draw color box
        pygame.draw.rect(surface, color, rect)
        pygame.draw.rect(surface, (100, 100, 100), rect, 1)

        # Draw label
        y_offset = rect.centery - font.size(label)[1] // 2
        x_offset = rect.right + 8
        surface.blit(font.render(label, True, color_text), (x_offset, y_offset))


def draw_tabs(
    surface: pygame.Surface,
    tabs: List[tuple[str, pygame.Rect, bool]],
    font: pygame.font.Font,
    color_selected: tuple = (37, 125, 224),
    color_unselected: tuple = (200, 200, 200),
    color_border: tuple = (180, 180, 180)
) -> None:
    """Draw tab headers."""
    for label, rect, is_selected in tabs:
        color = color_selected if is_selected else color_unselected
        pygame.draw.rect(surface, color, rect)

        # Label
        text = font.render(label, True, (255, 255, 255))
        text_rect = text.get_rect(center=rect.center)
        surface.blit(text, text_rect)

        # Border (select selected tab)
        if is_selected:
            pygame.draw.rect(surface, color_border, rect, 2)


def draw_cups(
    surface: pygame.Surface,
    cup_centers: List[int],
    ball_positions: List[int],
    cup_radius: int = 100,
    ball_visible: bool = True,
    cup_idx: int = -1
) -> None:
    """
    Draw three cups as ellipses with a ball on top.

    Args:
        surface: pygame surface
        cup_centers: x positions of cup centers
        ball_positions: which cup index (0, 1, 2) has the ball
        cup_radius: radius of cup opening
        ball_visible: whether to draw the ball
        cup_idx: currently selected cup for visual emphasis (-1 = none)
    """
    cup_color = (220, 220, 220)  # light gray base
    highlight_color = (180, 180, 180)
    selected_color = (100, 150, 255, 100)  # blue tint for selected

    ball_color = (255, 200, 0)  # golden

    for i, cx in enumerate(cup_centers):
        y_base = 400  # cup base y position
        y_top = y_base - cup_radius * 2

        # Draw cup base (rectangle)
        cup_bottom = y_base + 30
        base_width = cup_radius * 1.2
        pygame.draw.rect(
            surface, cup_color,
            (cx - base_width//2, y_top + cup_radius, base_width, 30),
            0, border_radius=4
        )

        # Draw cup body (ellipse)
        ellipse_rect = pygame.Rect(cx - cup_radius, y_top, cup_radius * 2, cup_radius * 2)
        pygame.draw.ellipse(surface, cup_color, ellipse_rect, 0)

        # Cup highlight
        pygame.draw.ellipse(surface, highlight_color, ellipse_rect, 1)

        # Draw ball on cup (if visible and ball is here)
        if ball_visible and i in ball_positions:
            ball_y = y_top + cup_radius + 10
            pygame.draw.circle(surface, ball_color, (cx, ball_y), cup_radius // 3)
            # Ball highlight
            pygame.draw.circle(surface, (255, 230, 0), (cx - 5, ball_y - 5), 4)

        # Selected cup highlight
        if i == cup_idx:
            highlight_rect = pygame.Rect(cx - cup_radius - 5, y_top - 5, cup_radius * 2 + 10, cup_radius * 2 + 10)
            s = pygame.Surface((highlight_rect.width, highlight_rect.height), pygame.SRCALPHA)
            s.fill((100, 150, 255, 80))
            surface.blit(s, highlight_rect.topleft)


def draw_ball_at_position(
    surface: pygame.Surface,
    x: int,
    y: int,
    radius: int = 30,
    color: tuple = (255, 200, 0)
) -> None:
    """Draw a ball at the given screen position."""
    pygame.draw.circle(surface, color, (x, y), radius)
    # Highlight
    pygame.draw.circle(surface, (255, 230, 0), (x - 5, y - 5), radius // 3)


def draw_slider(
    surface: pygame.Surface,
    rect: pygame.Rect,
    value: float,
    thumb_size: int = 20,
    color_track: tuple = (180, 180, 180),
    color_fill: tuple = (37, 125, 224),
    color_thumb: tuple = (37, 125, 224)
) -> None:
    """Draw a horizontal slider with draggable thumb."""
    # Track
    track_rect = pygame.Rect(rect.left, rect.centery - rect.width // 2, rect.width, 4)
    pygame.draw.rect(surface, color_track, track_rect)

    # Fill (filled portion)
    fill_width = int(rect.width * value)
    fill_rect = pygame.Rect(rect.left, rect.centery - 2, fill_width, 4)
    pygame.draw.rect(surface, color_fill, fill_rect)

    # Thumb
    thumb_x = rect.left + int(rect.width * value)
    thumb_rect = pygame.Rect(thumb_x - thumb_size // 2, rect.top - thumb_size // 2 + 2, thumb_size, thumb_size)
    pygame.draw.rect(surface, color_thumb, thumb_rect, 0, border_radius=6)
    pygame.draw.rect(surface, (100, 100, 100), thumb_rect, 2, border_radius=6)


def draw_number_label(
    surface: pygame.Surface,
    text: str,
    pos: tuple[int, int],
    font: pygame.font.Font,
    color: tuple = (25, 25, 25),
    bg_color: Optional[tuple] = None,
    anchor: str = "midtop"
) -> None:
    """Draw a number/percentage label with optional background."""
    rendered = font.render(text, True, color)

    if bg_color:
        bg_rect = rendered.get_rect()**{**{'topleft': pos}, **{anchor: pos}}[anchor]
        bg_surface = pygame.Surface(bg_rect.size, pygame.SRCALPHA)
        bg_surface.fill(bg_color + (180,))  # semi-transparent
        surface.blit(bg_surface, bg_rect.topleft)

    label_rect = rendered.get_rect(**{anchor: pos})
    surface.blit(rendered, label_rect)