"""
Constants for the 3 Cups 1 Ball simulator.
Colors, fonts, and layout dimensions.
"""

# Window dimensions
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 60

# Colors (light theme on white background)
COLORS = {
    # Backgrounds and surfaces
    "SURFACE": (255, 255, 255),          # window background #FFFFFF
    "CUP_FACE": (245, 245, 245),         # #F5F5F5 light gray for cup top
    "CUP_BASE": (220, 220, 220),         # #DCDCDC for cup bottom
    "BALL": (255, 200, 0),               # #FFC800 golden ball
    "CUP_HIGHLIGHT": (100, 100, 100, 180), # semi-transparent for cup highlight

    # Text
    "TEXT_PRIMARY": (25, 25, 25),        # #191919 dark
    "TEXT_SECONDARY": (102, 102, 102),   # #666666 medium gray
    "TEXT_DISABLED": (180, 180, 180),    # light gray for disabled

    # UI borders and lines
    "AXIS": (194, 194, 194),             # #C2C2C2
    "GRID": (231, 231, 231),             # #E7E7E7
    "BORDER": (180, 180, 180),           # UI element borders
    "BUTTON_BORDER": (100, 100, 100),    # button border

    # Data series colors (from dataviz validated palette)
    "SERIES_1": (37, 125, 224),          # #257DE0 blue
    "SERIES_2": (244, 114, 48),          # #F47230 orange
    "SERIES_3": (0, 184, 148),           # #00B894 aqua
    "SERIES_4": (242, 166, 0),           # #F2A600 yellow (needs label)

    # Status colors
    "GOOD": (10, 172, 35),               # #0AAC23 green
    "WARNING": (251, 179, 21),           # #FBB315 orange

    # Histograms and distributions
    "HISTOGRAM_BAR": (100, 149, 237),    # Cornflower blue
    "NORMAL_OVERLAY": (220, 20, 60),     # Crimson red
    "THEORETICAL_LINE": (150, 150, 150), # gray dashed line
    "BINOMIAL_POINT": (60, 120, 200),    # darker blue for points

    # Interactive elements
    "SELECTED_TAB": (37, 125, 224),      # S1 blue
    "UNSELECTED_TAB": (200, 200, 200),   # light gray
    "SLIDER_BG": (180, 180, 180),        # gray slider track
    "SLIDER_HANDLE": (37, 125, 224),     # blue slider knob
    "PROGRESS_FILL": (0, 150, 0),        # green progress bar
    "PROGRESS_BG": (220, 220, 220),      # light gray progress track
}

# Font sizes
FONT_SIZES = {
    "AXIS_TICK": 14,
    "LABEL": 18,
    "TITLE": 24,
    "HERO": 32,        # for win rate, percentages
    "SMALL": 12,
    "BUTTON": 16,
}

# Layout margins and spacing
MARGINS = {
    "LEFT": 80,
    "RIGHT": 40,
    "TOP": 40,
    "BOTTOM": 60,
}

# Screen regions (for three-tab layout)
SCREEN_REGIONS = {
    # Play screen
    "PLAY": {
        "title_y": 40,
        "cup_area_top": 120,
        "cup_area_bottom": 450,
        "tally_area": 480,
    },
    # Simulate screen
    "SIMULATE": {
        "title_y": 40,
        "chart_top": 100,
        "chart_height": 400,
        "controls_y": 540,
        "progress_y": 580,
    },
    # Distributions screen
    "DISTRIBUTIONS": {
        "title_y": 40,
        "chart_top": 100,
        "chart_height": 450,
        "controls_y": 560,
        "info_y": 600,
    },
}

# Cup dimensions
CUP_RADIUS = 100
CUP_WIDTH = 220  # width of cup face (ellipse)

# Slider dimensions
SLIDER_HEIGHT = 30
SLIDER_THUMB_SIZE = 20

# Button dimensions
BUTTON_WIDTH = 120
BUTTON_HEIGHT = 40

# Tab dimensions
TAB_HEIGHT = 40
TAB_WIDTH = 120

# Animation
SWAP_DURATION = 0.15  # seconds per swap animation
SHUFFLE_DURATION = 8 * 0.15  # total shuffle time (8 swaps)