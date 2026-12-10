"""
Reordable UI widgets for the 3 Cups 1 Ball simulator.
"""
from __future__ import annotations
import pygame
from typing import Optional, Tuple, Callable, List


class Button:
    """A simple clickable button."""

    def __init__(
        self,
        rect: pygame.Rect,
        text: str,
        font: pygame.font.Font,
        callback: Optional[Callable[[], None]] = None,
        color_fill: Tuple[int, int, int] = (220, 220, 220),
        color_border: Tuple[int, int, int] = (100, 100, 100),
        color_text: Tuple[int, int, int] = (25, 25, 25)
    ):
        self.rect = rect
        self.text = text
        self.font = font
        self.callback = callback
        self.color_fill = color_fill
        self.color_border = color_border
        self.color_text = color_text
        self.hovered = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Handle mouse events. Returns True if clicked."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                if self.callback:
                    self.callback()
                return True
        elif event.type == pygame.MOUSEMOTION:
            self.hovered = self.rect.collidepoint(event.pos)
        return False

    def draw(self, surface: pygame.Surface) -> None:
        color = (min(255, self.color_fill[0] + 30),
                 min(255, self.color_fill[1] + 30),
                 min(255, self.color_fill[2] + 30)) if self.hovered else self.color_fill

        pygame.draw.rect(surface, color, self.rect, 0, border_radius=6)
        pygame.draw.rect(surface, self.color_border, self.rect, 2, border_radius=6)

        text = self.font.render(self.text, True, self.color_text)
        text_rect = text.get_rect(center=self.rect.center)
        surface.blit(text, text_rect)


class Slider:
    """A horizontal slider for selecting a value."""

    def __init__(
        self,
        rect: pygame.Rect,
        min_val: float = 0.0,
        max_val: float = 1.0,
        initial_val: float = 0.5,
        callback: Optional[Callable[[float], None]] = None,
        color_track: Tuple[int, int, int] = (180, 180, 180),
        color_fill: Tuple[int, int, int] = (37, 125, 224),
        thumb_size: int = 20
    ):
        self.rect = rect
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.callback = callback
        self.color_track = color_track
        self.color_fill = color_fill
        self.thumb_size = thumb_size
        self.dragging = False
        self._font = pygame.font.SysFont(None, 14)

    def _ratio(self) -> float:
        span = self.max_val - self.min_val
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, (self.value - self.min_val) / span))

    def _update_from_mouse_x(self, mouse_x: int) -> None:
        if self.rect.width <= 0:
            return
        relative_x = mouse_x - self.rect.left
        clamped_x = max(0, min(self.rect.width, relative_x))
        new_val = self.min_val + (clamped_x / self.rect.width) * (self.max_val - self.min_val)
        self.value = max(self.min_val, min(self.max_val, new_val))

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle mouse events for dragging."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit_rect = self.rect.inflate(self.thumb_size, 10)
            if hit_rect.collidepoint(event.pos):
                self.dragging = True
                self._update_from_mouse_x(event.pos[0])
                if self.callback:
                    self.callback(self.value)

        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.dragging:
                self.dragging = False
                if self.callback:
                    self.callback(self.value)

        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._update_from_mouse_x(event.pos[0])
            if self.callback:
                self.callback(self.value)

    def draw(self, surface: pygame.Surface) -> None:
        ratio = self._ratio()

        # Track
        track_rect = pygame.Rect(self.rect.left, self.rect.centery - 2, self.rect.width, 4)
        pygame.draw.rect(surface, self.color_track, track_rect)

        # Fill
        fill_width = int(ratio * self.rect.width)
        fill_rect = pygame.Rect(self.rect.left, self.rect.centery - 2, fill_width, 4)
        pygame.draw.rect(surface, self.color_fill, fill_rect)

        # Thumb
        thumb_x = self.rect.left + fill_width
        thumb_rect = pygame.Rect(
            thumb_x - self.thumb_size // 2,
            self.rect.centery - self.thumb_size // 2,
            self.thumb_size,
            self.thumb_size,
        )
        pygame.draw.rect(surface, self.color_fill, thumb_rect, 0, border_radius=6)
        pygame.draw.rect(surface, (100, 100, 100), thumb_rect, 2, border_radius=6)

        # Value label
        label = self._font.render(f"{self.value:.2f}", True, (25, 25, 25))
        label_rect = label.get_rect(midtop=(thumb_x, self.rect.bottom + 4))
        surface.blit(label, label_rect)

    @property
    def font(self) -> pygame.font.Font:
        return self._font


class TextInput:
    """A simple text input box for entering numbers."""

    def __init__(
        self,
        rect: pygame.Rect,
        font: pygame.font.Font,
        placeholder: str = "",
        callback: Optional[Callable[[str], None]] = None,
        max_length: int = 20,
        color_bg: Tuple[int, int, int] = (255, 255, 255),
        color_border: Tuple[int, int, int] = (100, 100, 100),
        color_text: Tuple[int, int, int] = (25, 25, 25)
    ):
        self.rect = rect
        self.font = font
        self.placeholder = placeholder
        self.callback = callback
        self.max_length = max_length
        self.color_bg = color_bg
        self.color_border = color_border
        self.color_text = color_text
        self.text = ""
        self.active = False
        self.cursor_pos = 0

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle keyboard and mouse events."""
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)

        if not self.active:
            return

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                if self.cursor_pos > 0:
                    self.text = self.text[:self.cursor_pos - 1] + self.text[self.cursor_pos:]
                    self.cursor_pos -= 1
            elif event.key == pygame.K_DELETE:
                if self.cursor_pos < len(self.text):
                    self.text = self.text[:self.cursor_pos] + self.text[self.cursor_pos + 1:]
            elif event.key == pygame.K_RETURN:
                if self.callback:
                    self.callback(self.text)
            elif event.key == pygame.K_LEFT:
                self.cursor_pos = max(0, self.cursor_pos - 1)
            elif event.key == pygame.K_RIGHT:
                self.cursor_pos = min(len(self.text), self.cursor_pos + 1)
            elif event.key == pygame.K_HOME:
                self.cursor_pos = 0
            elif event.key == pygame.K_END:
                self.cursor_pos = len(self.text)
            elif event.key == pygame.K_TAB:
                pass  # ignore
            elif event.unicode.isprintable() and len(self.text) < self.max_length:
                self.text = self.text[:self.cursor_pos] + event.unicode + self.text[self.cursor_pos:]
                self.cursor_pos += 1

        if event.type == pygame.MOUSEWHEEL:
            # Ignore scroll events
            pass

    def draw(self, surface: pygame.Surface) -> None:
        bg_color = (255, 255, 200) if self.active else self.color_bg

        # Background
        pygame.draw.rect(surface, bg_color, self.rect, 0, border_radius=4)
        pygame.draw.rect(surface, self.color_border, self.rect, 2, border_radius=4)

        # Text
        display_text = self.text if self.text else self.placeholder
        text_color = self.color_text if self.text else (150, 150, 150)

        text_surf = self.font.render(display_text, True, text_color)
        text_rect = text_surf.get_rect(midleft=(self.rect.left + 6, self.rect.centery))
        surface.blit(text_surf, text_rect)

        # Cursor
        if self.active and len(self.text) < self.max_length:
            cursor_offset = self.font.size(self.text[:self.cursor_pos])[0]
            cursor_x = self.rect.left + 6 + cursor_offset + 1
            cursor_height = max(text_surf.get_height(), self.font.get_height())
            cursor_y = self.rect.centery - cursor_height // 2
            pygame.draw.line(surface, self.color_text, (cursor_x, cursor_y),
                             (cursor_x, cursor_y + cursor_height))

    def set_text(self, text: str) -> None:
        """Set the text content."""
        self.text = str(text)[:self.max_length]
        self.cursor_pos = len(self.text)

    def get_text(self) -> str:
        """Get the current text."""
        return self.text

    def get_int(self, default: int = 0) -> int:
        """Try to parse as integer."""
        try:
            return int(self.text)
        except ValueError:
            return default


class Tab:
    """A tab button in a tab widget."""

    def __init__(self, label: str, rect: pygame.Rect, font: pygame.font.Font, selected: bool = False):
        self.label = label
        self.rect = rect
        self.font = font
        self.selected = selected

    def is_hovered(self, pos: tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)

    def draw(self, surface: pygame.Surface) -> None:
        color_fill = (37, 125, 224) if self.selected else (200, 200, 200)
        color_text = (255, 255, 255) if self.selected else (0, 0, 0)

        pygame.draw.rect(surface, color_fill, self.rect)
        if self.selected:
            pygame.draw.rect(surface, (100, 100, 100), self.rect, 2, border_radius=6)

        text = self.font.render(self.label, True, color_text)
        text_rect = text.get_rect(center=self.rect.center)
        surface.blit(text, text_rect)


class TabWidget:
    """A widget for switching between tabs."""

    def __init__(
        self,
        tabs: List[str],
        selected_index: int = 0,
        callback: Optional[Callable[[int], None]] = None,
        tab_width: int = 120,
        tab_height: int = 40,
        font: Optional[pygame.font.Font] = None
    ):
        self.tabs = tabs
        self.selected = selected_index
        self.callback = callback
        self.tab_width = tab_width
        self.tab_height = tab_height

        if font is None:
            font = pygame.font.SysFont(None, 18)
        self.font = font

        # Layout tabs horizontally at top
        start_x = 40
        self.tab_rects = []
        for i, label in enumerate(tabs):
            rect = pygame.Rect(start_x + i * (tab_width + 5), 10, tab_width, tab_height)
            self.tab_rects.append(rect)

    def handle_event(self, event: pygame.event.Event) -> None:
        """Handle mouse clicks to select tabs."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in enumerate(self.tab_rects):
                if rect.collidepoint(event.pos):
                    if i != self.selected:
                        self.selected = i
                        if self.callback:
                            self.callback(i)
                    break

    def draw(self, surface: pygame.Surface) -> None:
        for i, label in enumerate(self.tabs):
            tab = Tab(label, self.tab_rects[i], self.font, i == self.selected)
            tab.draw(surface)

    def select(self, index: int) -> None:
        """Select a tab by index."""
        if 0 <= index < len(self.tabs):
            self.selected = index


class NumberDisplay:
    """A display for showing a number with a label."""

    def __init__(
        self,
        pos: Tuple[int, int],
        font: pygame.font.Font,
        label: str = "",
        color: Tuple[int, int, int] = (25, 25, 25)
    ):
        self.pos = pos
        self.font = font
        self.label = label
        self.color = color
        self._value = 0.0
        self._precision = 3

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, v: float) -> None:
        self._value = v

    def set_precision(self, p: int) -> None:
        self._precision = p

    def draw(self, surface: pygame.Surface) -> None:
        # Draw label above
        if self.label:
            label = self.font.render(self.label, True, (100, 100, 100))
            label_rect = label.get_rect(midtop=self.pos)
            surface.blit(label, label_rect)

        # Draw value
        format_str = f"{{:.{self._precision}g}}"
        text = format_str.format(self._value)
        value = self.font.render(text, True, self.color)
        value_rect = value.get_rect(midtop=(self.pos[0], self.pos[1] + 20))
        surface.blit(value, value_rect)


class ProgressBar:
    """A simple progress bar display."""

    def __init__(
        self,
        rect: pygame.Rect,
        color_fill: Tuple[int, int, int] = (0, 150, 0),
        color_bg: Tuple[int, int, int] = (220, 220, 220),
        color_border: Tuple[int, int, int] = (100, 100, 100),
        show_label: bool = True,
        font: Optional[pygame.font.Font] = None
    ):
        self.rect = rect
        self.color_fill = color_fill
        self.color_bg = color_bg
        self.color_border = color_border
        self.show_label = show_label
        if font is None:
            font = pygame.font.SysFont(None, 14)
        self.font = font

    def draw(self, surface: pygame.Surface, progress: float, label: str = "") -> None:
        clamped = max(0.0, min(1.0, progress))
        bg_rect = self.rect.inflate(-2, -2)
        pygame.draw.rect(surface, self.color_bg, bg_rect, 0, border_radius=4)

        fill_width = int(bg_rect.width * clamped)
        if fill_width > 0:
            fill_rect = pygame.Rect(bg_rect.topleft, (fill_width, bg_rect.height))
            pygame.draw.rect(surface, self.color_fill, fill_rect, 0, border_radius=4)

        pygame.draw.rect(surface, self.color_border, self.rect, 2, border_radius=6)

        if self.show_label and label:
            text = self.font.render(label, True, (25, 25, 25))
            text_rect = text.get_rect(center=self.rect.center)
            surface.blit(text, text_rect)


class Label:
    """A simple text label."""

    _VALID_ANCHORS = {
        "topleft", "midtop", "topright",
        "midleft", "center", "midright",
        "bottomleft", "midbottom", "bottomright",
    }

    def __init__(self, text: str, pos: Tuple[int, int], font: pygame.font.Font,
                 color: Tuple[int, int, int] = (25, 25, 25), anchor: str = "topleft"):
        self.text = text
        self.pos = pos
        self.font = font
        self.color = color
        self.anchor = anchor

    def set_text(self, text: str) -> None:
        self.text = text

    def draw(self, surface: pygame.Surface) -> None:
        rendered = self.font.render(self.text, True, self.color)
        anchor = "midtop" if self.anchor == "topcenter" else self.anchor
        if anchor in self._VALID_ANCHORS:
            rect = rendered.get_rect(**{anchor: self.pos})
        else:
            rect = rendered.get_rect(topleft=self.pos)
        surface.blit(rendered, rect)