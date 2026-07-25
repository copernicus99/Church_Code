"""
=========================================================
renderer.py

Project:
    Artistic Patio Generator

Purpose:
    Render patio layouts as accurate, scaled drawings.

Responsibilities:
    - Draw the patio boundary to scale.
    - Draw each stone as one complete rectangle.
    - Apply consistent colors by stone size.
    - Label stones with their actual dimensions.
    - Optionally display placement IDs.
    - Display patio dimensions.
    - Display the overall score and rating.
    - Display component scores and pattern metadata.
    - Produce Matplotlib Figure objects.
    - Save individual drawings as PNG, SVG, or PDF.
    - Provide figure output for pdf_output.py.

This module does not generate, modify, or score layouts.

Coordinate convention:
    The logical patio origin is the upper-left corner.

    geometry.py uses:
        x increasing left to right
        y increasing top to bottom

    Matplotlib normally uses:
        y increasing bottom to top

    The renderer reverses the y-axis so the drawing matches
    the logical board coordinates.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math
from typing import (
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from geometry import (
    GRID_SIZE,
    GridPoint,
    StonePlacement,
    border_contact_length_grid,
    grid_to_feet,
)
from optimizer import OptimizedPattern, OptimizerScore
from scoring import LayoutScore, display_category_name
from settings import Patio


# =========================================================
# Exceptions
# =========================================================

class RenderingError(Exception):
    """Base exception for patio-rendering errors."""


class InvalidRenderConfiguration(RenderingError):
    """Raised when renderer settings are invalid."""


# =========================================================
# Color palette
# =========================================================

DEFAULT_STONE_COLORS: Dict[str, str] = {
    "1x1": "#F2E8D5",
    "1x1.5": "#E8D8BD",
    "1x2": "#DCC7A6",
    "1x2.5": "#CFB78F",
    "1x3": "#C2A779",
    "1.5x1.5": "#E6DFCE",
    "1.5x2": "#D7CEB9",
    "1.5x2.5": "#C8BDA4",
    "1.5x3": "#B9AC8E",
    "2x2": "#D4D7CF",
    "2x2.5": "#C2C8BC",
    "2x3": "#AEB7A8",
}

DEFAULT_EDGE_COLOR = "#292929"
DEFAULT_PATIO_BACKGROUND = "#FAFAF7"
DEFAULT_GRID_COLOR = "#D8D8D2"
DEFAULT_TEXT_COLOR = "#202020"


# =========================================================
# Renderer configuration
# =========================================================

@dataclass(frozen=True)
class RenderConfig:
    """
    Controls patio drawing appearance.

    figure_width_inches:
        Total figure width.

    figure_height_inches:
        Total figure height.

    drawing_margin_ft:
        Empty margin around the patio drawing, measured in feet.

    show_stone_labels:
        Display canonical stone dimensions inside each stone.

    show_placement_ids:
        Display each physical stone's placement ID.

    show_rotation_marker:
        Add 'R' to rotated rectangular stones.

    show_grid:
        Display the half-foot logical grid.

    show_minor_grid:
        Display every half-foot line. If False, only whole-foot
        grid lines are displayed.

    show_axes:
        Display coordinate ticks and axis labels.

    show_dimensions:
        Display patio width and height dimension lines.

    show_score_panel:
        Display overall and component scores.

    show_legend:
        Display a legend of stone sizes used in the layout.

    show_pattern_metadata:
        Display seed, pattern ID, stone count, and attempt number.

    equal_aspect:
        Ensure one foot horizontally equals one foot vertically.

    stone_edge_width:
        Width of stone outlines.

    patio_edge_width:
        Width of outside patio boundary.

    label_font_size:
        Default stone-label font size.

    minimum_label_font_size:
        Minimum label size for small stones.

    title_font_size:
        Figure-title font size.

    score_font_size:
        Score-panel font size.

    legend_font_size:
        Legend font size.

    label_dimensions_in_feet:
        Use labels such as '2 x 3' rather than stone type codes.

    include_units_in_stone_labels:
        Add 'ft' to each stone label.

    color_by_stone_type:
        Use one consistent color for each canonical stone size.

    monochrome:
        Draw all stones with one neutral fill.

    transparent_background:
        Produce a transparent figure background.

    dpi:
        Resolution used when saving raster files.
    """

    figure_width_inches: float = 11.0
    figure_height_inches: float = 8.5

    drawing_margin_ft: float = 0.50

    show_stone_labels: bool = True
    show_placement_ids: bool = False
    show_rotation_marker: bool = False

    show_grid: bool = False
    show_minor_grid: bool = False
    show_axes: bool = True

    show_dimensions: bool = True
    show_score_panel: bool = True
    show_legend: bool = True
    show_pattern_metadata: bool = True

    equal_aspect: bool = True

    stone_edge_width: float = 1.1
    patio_edge_width: float = 2.2

    label_font_size: float = 7.0
    minimum_label_font_size: float = 4.5

    title_font_size: float = 15.0
    score_font_size: float = 8.5
    legend_font_size: float = 7.5

    label_dimensions_in_feet: bool = True
    include_units_in_stone_labels: bool = False

    color_by_stone_type: bool = True
    monochrome: bool = False

    monochrome_fill: str = "#E2DED5"

    patio_background: str = DEFAULT_PATIO_BACKGROUND
    patio_edge_color: str = DEFAULT_EDGE_COLOR
    stone_edge_color: str = DEFAULT_EDGE_COLOR
    grid_color: str = DEFAULT_GRID_COLOR
    text_color: str = DEFAULT_TEXT_COLOR

    transparent_background: bool = False

    dpi: int = 200

    def __post_init__(self) -> None:
        positive_values = {
            "figure_width_inches": self.figure_width_inches,
            "figure_height_inches": self.figure_height_inches,
            "stone_edge_width": self.stone_edge_width,
            "patio_edge_width": self.patio_edge_width,
            "label_font_size": self.label_font_size,
            "minimum_label_font_size": (
                self.minimum_label_font_size
            ),
            "title_font_size": self.title_font_size,
            "score_font_size": self.score_font_size,
            "legend_font_size": self.legend_font_size,
        }

        for name, value in positive_values.items():
            if value <= 0:
                raise InvalidRenderConfiguration(
                    f"{name} must be greater than zero."
                )

        if self.drawing_margin_ft < 0:
            raise InvalidRenderConfiguration(
                "drawing_margin_ft cannot be negative."
            )

        if self.dpi <= 0:
            raise InvalidRenderConfiguration(
                "dpi must be greater than zero."
            )


# =========================================================
# Rendered-layout metadata
# =========================================================

@dataclass(frozen=True)
class RenderMetadata:
    """Optional metadata displayed around a patio layout."""

    pattern_number: Optional[int] = None

    pattern_id: Optional[str] = None

    seed: Optional[int] = None

    generation_attempt: Optional[int] = None

    stone_count: Optional[int] = None

    overall_score: Optional[float] = None

    rating: Optional[float] = None

    grade: Optional[str] = None

    component_scores: Mapping[str, float] = field(
        default_factory=dict
    )

    penalties: Mapping[str, float] = field(
        default_factory=dict
    )

    notes: Tuple[str, ...] = ()


# =========================================================
# Patio renderer
# =========================================================

class PatioRenderer:
    """
    Render scaled patio layout drawings.

    Basic use:

        renderer = PatioRenderer()

        figure = renderer.render_layout(
            patio,
            placements,
        )

        figure.savefig("pattern.png")
    """

    def __init__(
        self,
        config: Optional[RenderConfig] = None,
        *,
        stone_colors: Optional[
            Mapping[str, str]
        ] = None,
    ) -> None:
        self.config = config or RenderConfig()

        self.stone_colors: Dict[str, str] = dict(
            DEFAULT_STONE_COLORS
        )

        if stone_colors:
            self.stone_colors.update(
                stone_colors
            )

    # -----------------------------------------------------
    # Public rendering methods
    # -----------------------------------------------------

    def render_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
        *,
        metadata: Optional[RenderMetadata] = None,
        title: Optional[str] = None,
    ) -> Figure:
        """
        Render one patio layout and return a Matplotlib Figure.

        The caller is responsible for closing the figure after
        saving or adding it to a multipage PDF.
        """
        placement_list = tuple(placements)

        self._validate_layout(
            patio,
            placement_list,
        )

        metadata = metadata or RenderMetadata(
            stone_count=len(placement_list)
        )

        figure = plt.figure(
            figsize=(
                self.config.figure_width_inches,
                self.config.figure_height_inches,
            ),
            dpi=self.config.dpi,
        )

        if self.config.show_score_panel:
            patio_axes = figure.add_axes(
                [0.07, 0.12, 0.64, 0.78]
            )

            panel_axes = figure.add_axes(
                [0.74, 0.10, 0.23, 0.80]
            )

            panel_axes.axis("off")

        else:
            patio_axes = figure.add_axes(
                [0.08, 0.10, 0.84, 0.82]
            )

            panel_axes = None

        self._configure_figure_background(
            figure
        )

        self._draw_patio(
            axes=patio_axes,
            patio=patio,
            placements=placement_list,
        )

        final_title = (
            title
            if title is not None
            else self._default_title(
                metadata
            )
        )

        figure.suptitle(
            final_title,
            fontsize=self.config.title_font_size,
            color=self.config.text_color,
            fontweight="bold",
            y=0.965,
        )

        if panel_axes is not None:
            self._draw_information_panel(
                axes=panel_axes,
                patio=patio,
                placements=placement_list,
                metadata=metadata,
            )

        return figure

    def render_pattern(
        self,
        patio: Patio,
        pattern: OptimizedPattern,
        *,
        title: Optional[str] = None,
    ) -> Figure:
        """
        Render one OptimizedPattern returned by optimizer.py.
        """
        metadata = RenderMetadata(
            pattern_number=pattern.rank,
            pattern_id=pattern.pattern_id,
            seed=pattern.seed,
            generation_attempt=(
                pattern.generation_attempt
            ),
            stone_count=pattern.stone_count,
            overall_score=pattern.overall_score,
            rating=pattern.rating,
            grade=self._extract_grade(
                pattern.score
            ),
            component_scores=dict(
                pattern.score.component_scores
            ),
            penalties=dict(
                pattern.score.penalties
            ),
            notes=tuple(
                pattern.score.notes
            ),
        )

        return self.render_layout(
            patio=patio,
            placements=pattern.placements,
            metadata=metadata,
            title=title,
        )

    def render_scored_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
        score: LayoutScore,
        *,
        pattern_number: Optional[int] = None,
        pattern_id: Optional[str] = None,
        seed: Optional[int] = None,
        title: Optional[str] = None,
    ) -> Figure:
        """Render a layout directly from scoring.LayoutScore."""
        metadata = RenderMetadata(
            pattern_number=pattern_number,
            pattern_id=pattern_id,
            seed=seed,
            stone_count=len(placements),
            overall_score=score.overall_score,
            rating=score.rating,
            grade=score.grade,
            component_scores=dict(
                score.component_scores
            ),
            penalties=dict(
                score.penalties
            ),
            notes=tuple(score.notes),
        )

        return self.render_layout(
            patio=patio,
            placements=placements,
            metadata=metadata,
            title=title,
        )

    def save_layout(
        self,
        filename: str | Path,
        patio: Patio,
        placements: Sequence[StonePlacement],
        *,
        metadata: Optional[RenderMetadata] = None,
        title: Optional[str] = None,
        close_figure: bool = True,
    ) -> Path:
        """
        Render and save one layout.

        File type is determined from the filename extension.

        Supported Matplotlib formats generally include:
            PNG
            SVG
            PDF
            JPG
            TIFF
        """
        output_path = Path(filename)

        if not output_path.suffix:
            raise RenderingError(
                "The output filename must include an extension."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure = self.render_layout(
            patio=patio,
            placements=placements,
            metadata=metadata,
            title=title,
        )

        figure.savefig(
            output_path,
            dpi=self.config.dpi,
            bbox_inches="tight",
            transparent=(
                self.config.transparent_background
            ),
        )

        if close_figure:
            plt.close(figure)

        return output_path

    def save_pattern(
        self,
        filename: str | Path,
        patio: Patio,
        pattern: OptimizedPattern,
        *,
        title: Optional[str] = None,
        close_figure: bool = True,
    ) -> Path:
        """Render and save one optimized pattern."""
        output_path = Path(filename)

        if not output_path.suffix:
            raise RenderingError(
                "The output filename must include an extension."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure = self.render_pattern(
            patio=patio,
            pattern=pattern,
            title=title,
        )

        figure.savefig(
            output_path,
            dpi=self.config.dpi,
            bbox_inches="tight",
            transparent=(
                self.config.transparent_background
            ),
        )

        if close_figure:
            plt.close(figure)

        return output_path

    # -----------------------------------------------------
    # Main drawing
    # -----------------------------------------------------

    def _draw_patio(
        self,
        *,
        axes: Axes,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> None:
        """Draw patio background, stones, border, and dimensions."""
        axes.set_facecolor(
            self.config.patio_background
        )

        patio_width = patio.width_ft
        patio_height = patio.height_ft

        margin = self.config.drawing_margin_ft

        axes.set_xlim(
            -margin,
            patio_width + margin,
        )

        axes.set_ylim(
            patio_height + margin,
            -margin,
        )

        if self.config.equal_aspect:
            axes.set_aspect(
                "equal",
                adjustable="box",
            )

        self._draw_grid(
            axes,
            patio,
        )

        for placement in self._placement_draw_order(
            placements
        ):
            self._draw_stone(
                axes=axes,
                placement=placement,
            )

        self._draw_patio_boundary(
            axes=axes,
            patio=patio,
        )

        if self.config.show_dimensions:
            self._draw_patio_dimensions(
                axes=axes,
                patio=patio,
            )

        self._configure_axes(
            axes=axes,
            patio=patio,
        )

    def _draw_stone(
        self,
        *,
        axes: Axes,
        placement: StonePlacement,
    ) -> None:
        """Draw one physical stone as a complete rectangle."""
        x_ft = grid_to_feet(
            placement.x
        )

        y_ft = grid_to_feet(
            placement.y
        )

        width_ft = placement.width_ft
        height_ft = placement.height_ft

        fill_color = self._stone_fill_color(
            placement
        )

        patch = Rectangle(
            (x_ft, y_ft),
            width_ft,
            height_ft,
            facecolor=fill_color,
            edgecolor=self.config.stone_edge_color,
            linewidth=self.config.stone_edge_width,
            joinstyle="miter",
            zorder=3,
        )

        axes.add_patch(patch)

        if self.config.show_stone_labels:
            self._draw_stone_label(
                axes=axes,
                placement=placement,
            )

    def _draw_stone_label(
        self,
        *,
        axes: Axes,
        placement: StonePlacement,
    ) -> None:
        """Draw stone dimensions and optional placement ID."""
        center_x = grid_to_feet(
            placement.rectangle.center[0]
        )

        center_y = grid_to_feet(
            placement.rectangle.center[1]
        )

        label = self._stone_label_text(
            placement
        )

        font_size = self._stone_label_font_size(
            placement
        )

        axes.text(
            center_x,
            center_y,
            label,
            ha="center",
            va="center",
            fontsize=font_size,
            color=self.config.text_color,
            zorder=5,
            clip_on=True,
            linespacing=0.95,
        )

    def _draw_patio_boundary(
        self,
        *,
        axes: Axes,
        patio: Patio,
    ) -> None:
        """Draw the outside patio boundary."""
        boundary = Rectangle(
            (0.0, 0.0),
            patio.width_ft,
            patio.height_ft,
            facecolor="none",
            edgecolor=self.config.patio_edge_color,
            linewidth=self.config.patio_edge_width,
            zorder=8,
        )

        axes.add_patch(boundary)

    # -----------------------------------------------------
    # Grid and axes
    # -----------------------------------------------------

    def _draw_grid(
        self,
        axes: Axes,
        patio: Patio,
    ) -> None:
        """Draw optional whole-foot or half-foot grid lines."""
        if not self.config.show_grid:
            return

        if self.config.show_minor_grid:
            spacing = GRID_SIZE
            line_width = 0.35
            alpha = 0.55
        else:
            spacing = 1.0
            line_width = 0.45
            alpha = 0.65

        x = 0.0

        while x <= patio.width_ft + 1e-9:
            axes.axvline(
                x,
                color=self.config.grid_color,
                linewidth=line_width,
                alpha=alpha,
                zorder=1,
            )

            x += spacing

        y = 0.0

        while y <= patio.height_ft + 1e-9:
            axes.axhline(
                y,
                color=self.config.grid_color,
                linewidth=line_width,
                alpha=alpha,
                zorder=1,
            )

            y += spacing

    def _configure_axes(
        self,
        *,
        axes: Axes,
        patio: Patio,
    ) -> None:
        """Configure ticks, labels, and spines."""
        if not self.config.show_axes:
            axes.axis("off")
            return

        axes.set_xlabel(
            "Width (feet)",
            color=self.config.text_color,
        )

        axes.set_ylabel(
            "Height (feet)",
            color=self.config.text_color,
        )

        axes.xaxis.set_major_locator(
            MultipleLocator(1.0)
        )

        axes.yaxis.set_major_locator(
            MultipleLocator(1.0)
        )

        if self.config.show_minor_grid:
            axes.xaxis.set_minor_locator(
                MultipleLocator(GRID_SIZE)
            )

            axes.yaxis.set_minor_locator(
                MultipleLocator(GRID_SIZE)
            )

        axes.tick_params(
            axis="both",
            labelsize=7,
            colors=self.config.text_color,
        )

        for spine in axes.spines.values():
            spine.set_visible(False)

    # -----------------------------------------------------
    # Dimension lines
    # -----------------------------------------------------

    def _draw_patio_dimensions(
        self,
        *,
        axes: Axes,
        patio: Patio,
    ) -> None:
        """Draw overall width and height dimension annotations."""
        offset = max(
            self.config.drawing_margin_ft * 0.55,
            0.18,
        )

        extension = max(
            self.config.drawing_margin_ft * 0.18,
            0.08,
        )

        # Horizontal width dimension
        dimension_y = (
            patio.height_ft + offset
        )

        axes.annotate(
            "",
            xy=(0.0, dimension_y),
            xytext=(
                patio.width_ft,
                dimension_y,
            ),
            arrowprops={
                "arrowstyle": "|-|",
                "linewidth": 0.9,
                "color": self.config.text_color,
            },
            zorder=10,
        )

        axes.plot(
            [0.0, 0.0],
            [
                patio.height_ft,
                dimension_y + extension,
            ],
            color=self.config.text_color,
            linewidth=0.7,
            zorder=10,
        )

        axes.plot(
            [patio.width_ft, patio.width_ft],
            [
                patio.height_ft,
                dimension_y + extension,
            ],
            color=self.config.text_color,
            linewidth=0.7,
            zorder=10,
        )

        axes.text(
            patio.width_ft / 2.0,
            dimension_y + 0.05,
            f"{format_dimension(patio.width_ft)} ft",
            ha="center",
            va="bottom",
            fontsize=8,
            color=self.config.text_color,
            zorder=10,
        )

        # Vertical height dimension
        dimension_x = (
            patio.width_ft + offset
        )

        axes.annotate(
            "",
            xy=(dimension_x, 0.0),
            xytext=(
                dimension_x,
                patio.height_ft,
            ),
            arrowprops={
                "arrowstyle": "|-|",
                "linewidth": 0.9,
                "color": self.config.text_color,
            },
            zorder=10,
        )

        axes.plot(
            [
                patio.width_ft,
                dimension_x + extension,
            ],
            [0.0, 0.0],
            color=self.config.text_color,
            linewidth=0.7,
            zorder=10,
        )

        axes.plot(
            [
                patio.width_ft,
                dimension_x + extension,
            ],
            [
                patio.height_ft,
                patio.height_ft,
            ],
            color=self.config.text_color,
            linewidth=0.7,
            zorder=10,
        )

        axes.text(
            dimension_x + 0.05,
            patio.height_ft / 2.0,
            f"{format_dimension(patio.height_ft)} ft",
            ha="left",
            va="center",
            rotation=90,
            fontsize=8,
            color=self.config.text_color,
            zorder=10,
        )

    # -----------------------------------------------------
    # Information panel
    # -----------------------------------------------------

    def _draw_information_panel(
        self,
        *,
        axes: Axes,
        patio: Patio,
        placements: Sequence[StonePlacement],
        metadata: RenderMetadata,
    ) -> None:
        """Draw score, metadata, legend, and design notes."""
        current_y = 0.98

        current_y = self._draw_score_summary(
            axes=axes,
            metadata=metadata,
            start_y=current_y,
        )

        if self.config.show_pattern_metadata:
            current_y = self._draw_pattern_metadata(
                axes=axes,
                patio=patio,
                placements=placements,
                metadata=metadata,
                start_y=current_y,
            )

        if (
            self.config.show_score_panel
            and metadata.component_scores
        ):
            current_y = self._draw_component_scores(
                axes=axes,
                component_scores=(
                    metadata.component_scores
                ),
                start_y=current_y,
            )

        if self.config.show_legend:
            current_y = self._draw_stone_legend(
                axes=axes,
                placements=placements,
                start_y=current_y,
            )

        if metadata.notes:
            self._draw_notes(
                axes=axes,
                notes=metadata.notes,
                start_y=current_y,
            )

    def _draw_score_summary(
        self,
        *,
        axes: Axes,
        metadata: RenderMetadata,
        start_y: float,
    ) -> float:
        """Draw overall score, rating, and grade."""
        current_y = start_y

        axes.text(
            0.0,
            current_y,
            "PATTERN RATING",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=self.config.text_color,
        )

        current_y -= 0.055

        if metadata.overall_score is not None:
            axes.text(
                0.0,
                current_y,
                f"{metadata.overall_score:.1f} / 100",
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=17,
                fontweight="bold",
                color=self.config.text_color,
            )

            current_y -= 0.063

        if metadata.rating is not None:
            axes.text(
                0.0,
                current_y,
                f"{metadata.rating:.1f} / 10",
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=11,
                color=self.config.text_color,
            )

            current_y -= 0.047

        if metadata.grade:
            axes.text(
                0.0,
                current_y,
                metadata.grade,
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=9.5,
                fontweight="bold",
                color=self.config.text_color,
            )

            current_y -= 0.065

        self._draw_panel_rule(
            axes,
            current_y,
        )

        return current_y - 0.025

    def _draw_pattern_metadata(
        self,
        *,
        axes: Axes,
        patio: Patio,
        placements: Sequence[StonePlacement],
        metadata: RenderMetadata,
        start_y: float,
    ) -> float:
        """Draw pattern and patio details."""
        current_y = start_y

        axes.text(
            0.0,
            current_y,
            "PATTERN DETAILS",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color=self.config.text_color,
        )

        current_y -= 0.038

        details: List[Tuple[str, str]] = [
            (
                "Patio",
                (
                    f"{format_dimension(patio.width_ft)} x "
                    f"{format_dimension(patio.height_ft)} ft"
                ),
            ),
            (
                "Area",
                f"{patio.area:.2f} sq ft",
            ),
            (
                "Stones",
                str(
                    metadata.stone_count
                    if metadata.stone_count is not None
                    else len(placements)
                ),
            ),
        ]

        if metadata.pattern_id:
            details.append(
                (
                    "Pattern ID",
                    metadata.pattern_id,
                )
            )

        if metadata.seed is not None:
            details.append(
                (
                    "Seed",
                    str(metadata.seed),
                )
            )

        if metadata.generation_attempt is not None:
            details.append(
                (
                    "Attempt",
                    str(
                        metadata.generation_attempt
                    ),
                )
            )

        for label, value in details:
            axes.text(
                0.0,
                current_y,
                label,
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=self.config.score_font_size,
                fontweight="bold",
                color=self.config.text_color,
            )

            axes.text(
                0.40,
                current_y,
                value,
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=self.config.score_font_size,
                color=self.config.text_color,
            )

            current_y -= 0.034

        current_y -= 0.010

        self._draw_panel_rule(
            axes,
            current_y,
        )

        return current_y - 0.025

    def _draw_component_scores(
        self,
        *,
        axes: Axes,
        component_scores: Mapping[str, float],
        start_y: float,
    ) -> float:
        """Draw artistic score categories with mini bars."""
        current_y = start_y

        axes.text(
            0.0,
            current_y,
            "ARTISTIC SCORES",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color=self.config.text_color,
        )

        current_y -= 0.042

        ordered = self._ordered_component_scores(
            component_scores
        )

        for category, score in ordered:
            if current_y < 0.30:
                break

            display_name = self._short_category_name(
                category
            )

            axes.text(
                0.0,
                current_y,
                display_name,
                transform=axes.transAxes,
                ha="left",
                va="center",
                fontsize=7.2,
                color=self.config.text_color,
            )

            axes.text(
                1.0,
                current_y,
                f"{score:.0f}",
                transform=axes.transAxes,
                ha="right",
                va="center",
                fontsize=7.2,
                color=self.config.text_color,
            )

            bar_y = current_y - 0.015

            axes.add_patch(
                Rectangle(
                    (0.0, bar_y),
                    0.88,
                    0.008,
                    transform=axes.transAxes,
                    facecolor="#E5E5E2",
                    edgecolor="none",
                    clip_on=False,
                )
            )

            axes.add_patch(
                Rectangle(
                    (0.0, bar_y),
                    0.88
                    * max(
                        0.0,
                        min(100.0, score),
                    )
                    / 100.0,
                    0.008,
                    transform=axes.transAxes,
                    facecolor="#777A73",
                    edgecolor="none",
                    clip_on=False,
                )
            )

            current_y -= 0.047

        current_y -= 0.003

        self._draw_panel_rule(
            axes,
            current_y,
        )

        return current_y - 0.025

    def _draw_stone_legend(
        self,
        *,
        axes: Axes,
        placements: Sequence[StonePlacement],
        start_y: float,
    ) -> float:
        """Draw the used-stone quantities and colors."""
        current_y = start_y

        if current_y < 0.15:
            return current_y

        counts = count_stones(
            placements
        )

        axes.text(
            0.0,
            current_y,
            "STONES USED",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color=self.config.text_color,
        )

        current_y -= 0.041

        ordered_names = sorted(
            counts,
            key=stone_sort_key,
        )

        for stone_name in ordered_names:
            if current_y < 0.06:
                break

            color = (
                self.config.monochrome_fill
                if self.config.monochrome
                else self.stone_colors.get(
                    stone_name,
                    "#D8D3C5",
                )
            )

            axes.add_patch(
                Rectangle(
                    (0.0, current_y - 0.014),
                    0.065,
                    0.025,
                    transform=axes.transAxes,
                    facecolor=color,
                    edgecolor=(
                        self.config.stone_edge_color
                    ),
                    linewidth=0.5,
                    clip_on=False,
                )
            )

            axes.text(
                0.085,
                current_y,
                stone_name,
                transform=axes.transAxes,
                ha="left",
                va="center",
                fontsize=self.config.legend_font_size,
                color=self.config.text_color,
            )

            axes.text(
                0.58,
                current_y,
                f"x {counts[stone_name]}",
                transform=axes.transAxes,
                ha="left",
                va="center",
                fontsize=self.config.legend_font_size,
                color=self.config.text_color,
            )

            current_y -= 0.032

        return current_y

    def _draw_notes(
        self,
        *,
        axes: Axes,
        notes: Sequence[str],
        start_y: float,
    ) -> None:
        """Draw a limited number of explanatory score notes."""
        current_y = start_y

        if current_y < 0.11:
            return

        axes.text(
            0.0,
            current_y,
            "NOTES",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
            color=self.config.text_color,
        )

        current_y -= 0.040

        for note in notes[:3]:
            if current_y < 0.03:
                break

            wrapped_lines = wrap_text(
                note,
                maximum_characters=34,
            )

            axes.text(
                0.0,
                current_y,
                "• " + "\n  ".join(
                    wrapped_lines
                ),
                transform=axes.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color=self.config.text_color,
                linespacing=1.15,
            )

            current_y -= (
                0.031
                * len(wrapped_lines)
                + 0.012
            )

    # -----------------------------------------------------
    # Label and style helpers
    # -----------------------------------------------------

    def _stone_fill_color(
        self,
        placement: StonePlacement,
    ) -> str:
        """Return the stone's display fill color."""
        if self.config.monochrome:
            return self.config.monochrome_fill

        if not self.config.color_by_stone_type:
            return "#D8D3C5"

        return self.stone_colors.get(
            placement.stone_name,
            "#D8D3C5",
        )

    def _stone_label_text(
        self,
        placement: StonePlacement,
    ) -> str:
        """Create the text printed inside a stone."""
        if self.config.label_dimensions_in_feet:
            width = format_dimension(
                placement.width_ft
            )

            height = format_dimension(
                placement.height_ft
            )

            label = f"{width} x {height}"

            if (
                self.config
                .include_units_in_stone_labels
            ):
                label += " ft"

        else:
            label = placement.stone_name

        extra_lines = []

        if self.config.show_placement_ids:
            extra_lines.append(
                f"#{placement.placement_id}"
            )

        if (
            self.config.show_rotation_marker
            and placement.rotated
        ):
            extra_lines.append("R")

        if extra_lines:
            label += "\n" + " ".join(
                extra_lines
            )

        return label

    def _stone_label_font_size(
        self,
        placement: StonePlacement,
    ) -> float:
        """
        Scale the stone-label size to the physical stone area.
        """
        minimum_dimension = min(
            placement.width_ft,
            placement.height_ft,
        )

        area = placement.area_sq_ft

        size_factor = min(
            1.0,
            max(
                0.55,
                minimum_dimension / 1.5,
            ),
        )

        area_factor = min(
            1.0,
            max(
                0.60,
                math.sqrt(area) / 2.0,
            ),
        )

        calculated = (
            self.config.label_font_size
            * min(
                size_factor,
                area_factor,
            )
        )

        return max(
            self.config.minimum_label_font_size,
            calculated,
        )

    def _placement_draw_order(
        self,
        placements: Sequence[StonePlacement],
    ) -> Tuple[StonePlacement, ...]:
        """
        Return a deterministic draw order.

        Larger stones are drawn first. Since stones do not overlap,
        this affects only outline and label consistency.
        """
        return tuple(
            sorted(
                placements,
                key=lambda placement: (
                    -placement.rectangle.area_grid,
                    placement.y,
                    placement.x,
                    placement.placement_id,
                ),
            )
        )

    def _default_title(
        self,
        metadata: RenderMetadata,
    ) -> str:
        """Return the default figure title."""
        if metadata.pattern_number is not None:
            return (
                f"Artistic Patio Pattern "
                f"#{metadata.pattern_number}"
            )

        return "Artistic Patio Pattern"

    def _ordered_component_scores(
        self,
        scores: Mapping[str, float],
    ) -> List[Tuple[str, float]]:
        """Return component scores in intended display order."""
        preferred_order = (
            "center_weight",
            "outward_flow",
            "staggered_joints",
            "pattern_variety",
            "natural_transitions",
            "visual_weight_balance",
            "border_quality",
            "orientation_variety",
            "small_stone_distribution",
        )

        result = []

        for name in preferred_order:
            if name in scores:
                result.append(
                    (
                        name,
                        float(scores[name]),
                    )
                )

        remaining = sorted(
            (
                name,
                float(value),
            )
            for name, value in scores.items()
            if name not in preferred_order
        )

        result.extend(remaining)

        return result

    def _short_category_name(
        self,
        category: str,
    ) -> str:
        """Return compact score-category names for the panel."""
        names = {
            "center_weight": "Center Weight",
            "outward_flow": "Outward Flow",
            "staggered_joints": "Staggered Joints",
            "pattern_variety": "Pattern Variety",
            "natural_transitions": "Natural Transitions",
            "visual_weight_balance": "Visual Balance",
            "border_quality": "Border Quality",
            "orientation_variety": "Orientation Variety",
            "small_stone_distribution": "Small-Stone Spread",
        }

        return names.get(
            category,
            display_category_name(category),
        )

    def _draw_panel_rule(
        self,
        axes: Axes,
        y_position: float,
    ) -> None:
        """Draw a horizontal divider in the information panel."""
        axes.plot(
            [0.0, 1.0],
            [
                y_position,
                y_position,
            ],
            transform=axes.transAxes,
            color="#BEBEB8",
            linewidth=0.6,
            clip_on=False,
        )

    def _configure_figure_background(
        self,
        figure: Figure,
    ) -> None:
        """Set figure background."""
        if self.config.transparent_background:
            figure.patch.set_alpha(0.0)
        else:
            figure.patch.set_facecolor(
                "#FFFFFF"
            )

    def _extract_grade(
        self,
        score: OptimizerScore,
    ) -> Optional[str]:
        """
        Extract a grade from an optimizer score.

        OptimizerScore does not require a grade field, so this
        method derives one from the numeric score.
        """
        grade = getattr(
            score,
            "grade",
            None,
        )

        if grade:
            return str(grade)

        return rating_grade(
            score.overall_score
        )

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    def _validate_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> None:
        """Validate basic rendering assumptions."""
        if patio.width_ft <= 0:
            raise RenderingError(
                "Patio width must be positive."
            )

        if patio.height_ft <= 0:
            raise RenderingError(
                "Patio height must be positive."
            )

        ids = [
            placement.placement_id
            for placement in placements
        ]

        if len(ids) != len(set(ids)):
            raise RenderingError(
                "Placement IDs must be unique."
            )

        for placement in placements:
            rectangle = placement.rectangle

            if rectangle.left < 0 or rectangle.top < 0:
                raise RenderingError(
                    f"Stone {placement.placement_id} has "
                    "negative coordinates."
                )

            if (
                rectangle.right
                > patio.width_grid
                or rectangle.bottom
                > patio.height_grid
            ):
                raise RenderingError(
                    f"Stone {placement.placement_id} lies "
                    "outside the patio."
                )


# =========================================================
# Standalone utility functions
# =========================================================

def count_stones(
    placements: Iterable[StonePlacement],
) -> Dict[str, int]:
    """Return stone quantities by canonical size."""
    counts: Dict[str, int] = {}

    for placement in placements:
        counts[placement.stone_name] = (
            counts.get(
                placement.stone_name,
                0,
            )
            + 1
        )

    return counts


def stone_sort_key(
    stone_name: str,
) -> Tuple[float, float, str]:
    """
    Sort stone names approximately from largest to smallest.

    Names are expected in forms such as:
        1x1
        1.5x2.5
        2x3
    """
    try:
        width_text, height_text = (
            stone_name.lower().split("x")
        )

        width = float(width_text)
        height = float(height_text)

        return (
            -(width * height),
            -max(width, height),
            stone_name,
        )

    except (
        ValueError,
        AttributeError,
    ):
        return (
            0.0,
            0.0,
            stone_name,
        )


def format_dimension(
    value: float,
) -> str:
    """
    Format a dimension without unnecessary trailing zeros.

    Examples:
        1.0 -> "1"
        1.5 -> "1.5"
        2.0 -> "2"
    """
    if math.isclose(
        value,
        round(value),
        abs_tol=1e-9,
    ):
        return str(
            int(round(value))
        )

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
    )


def wrap_text(
    text: str,
    *,
    maximum_characters: int,
) -> Tuple[str, ...]:
    """Wrap text without requiring the textwrap module."""
    if maximum_characters <= 0:
        raise ValueError(
            "maximum_characters must be positive."
        )

    words = text.split()

    if not words:
        return ()

    lines: List[str] = []

    current = words[0]

    for word in words[1:]:
        proposed = (
            current + " " + word
        )

        if len(proposed) <= maximum_characters:
            current = proposed
        else:
            lines.append(current)
            current = word

    lines.append(current)

    return tuple(lines)


def rating_grade(
    score: float,
) -> str:
    """Return a descriptive rating from an overall score."""
    if score >= 95:
        return "Exceptional"

    if score >= 90:
        return "Excellent"

    if score >= 85:
        return "Very Good"

    if score >= 80:
        return "Good"

    if score >= 75:
        return "Above Average"

    if score >= 70:
        return "Acceptable"

    if score >= 60:
        return "Needs Improvement"

    if score >= 50:
        return "Weak"

    return "Poor"


# =========================================================
# Convenience factory
# =========================================================

def create_default_renderer() -> PatioRenderer:
    """Create the recommended full-color patio renderer."""
    return PatioRenderer(
        RenderConfig(
            figure_width_inches=11.0,
            figure_height_inches=8.5,
            drawing_margin_ft=0.50,
            show_stone_labels=True,
            show_placement_ids=False,
            show_rotation_marker=False,
            show_grid=False,
            show_minor_grid=False,
            show_axes=True,
            show_dimensions=True,
            show_score_panel=True,
            show_legend=True,
            show_pattern_metadata=True,
            equal_aspect=True,
            stone_edge_width=1.1,
            patio_edge_width=2.2,
            label_font_size=7.0,
            minimum_label_font_size=4.5,
            title_font_size=15.0,
            score_font_size=8.5,
            legend_font_size=7.5,
            label_dimensions_in_feet=True,
            include_units_in_stone_labels=False,
            color_by_stone_type=True,
            monochrome=False,
            transparent_background=False,
            dpi=200,
        )
    )


def create_monochrome_renderer() -> PatioRenderer:
    """Create a printer-friendly grayscale renderer."""
    return PatioRenderer(
        RenderConfig(
            figure_width_inches=11.0,
            figure_height_inches=8.5,
            drawing_margin_ft=0.50,
            show_stone_labels=True,
            show_placement_ids=False,
            show_rotation_marker=False,
            show_grid=False,
            show_minor_grid=False,
            show_axes=True,
            show_dimensions=True,
            show_score_panel=True,
            show_legend=True,
            show_pattern_metadata=True,
            equal_aspect=True,
            stone_edge_width=1.2,
            patio_edge_width=2.3,
            label_font_size=7.0,
            minimum_label_font_size=4.5,
            title_font_size=15.0,
            score_font_size=8.5,
            legend_font_size=7.5,
            label_dimensions_in_feet=True,
            include_units_in_stone_labels=False,
            color_by_stone_type=False,
            monochrome=True,
            monochrome_fill="#E1E1DD",
            transparent_background=False,
            dpi=200,
        )
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    from geometry import GridRectangle
    from scoring import create_default_scorer

    test_patio = Patio(
        width_ft=6.0,
        height_ft=5.0,
    )

    test_placements = (
        StonePlacement(
            placement_id=1,
            stone_name="2x3",
            rectangle=GridRectangle(
                x=4,
                y=2,
                width=4,
                height=6,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=2,
            stone_name="1x2",
            rectangle=GridRectangle(
                x=0,
                y=2,
                width=4,
                height=2,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=3,
            stone_name="1x1",
            rectangle=GridRectangle(
                x=0,
                y=0,
                width=2,
                height=2,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=4,
            stone_name="1x1",
            rectangle=GridRectangle(
                x=2,
                y=0,
                width=2,
                height=2,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=5,
            stone_name="1x2",
            rectangle=GridRectangle(
                x=8,
                y=0,
                width=4,
                height=2,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=6,
            stone_name="1.5x2",
            rectangle=GridRectangle(
                x=8,
                y=2,
                width=4,
                height=3,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=7,
            stone_name="1.5x2",
            rectangle=GridRectangle(
                x=0,
                y=4,
                width=4,
                height=3,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=8,
            stone_name="1x1.5",
            rectangle=GridRectangle(
                x=8,
                y=5,
                width=2,
                height=3,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=9,
            stone_name="1x1",
            rectangle=GridRectangle(
                x=10,
                y=5,
                width=2,
                height=2,
            ),
            rotated=False,
        ),
    )

    scorer = create_default_scorer()

    score = scorer.score_layout(
        test_patio,
        test_placements,
    )

    renderer = create_default_renderer()

    figure = renderer.render_scored_layout(
        patio=test_patio,
        placements=test_placements,
        score=score,
        pattern_number=1,
        pattern_id="TEST-0001",
        seed=12345,
    )

    output_file = Path(
        "renderer_test_pattern.png"
    )

    figure.savefig(
        output_file,
        dpi=renderer.config.dpi,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Renderer module test")
    print("-" * 55)

    print(
        "Output:",
        output_file.resolve(),
    )

    print(
        "Patio:",
        f"{test_patio.width_ft:g}",
        "x",
        f"{test_patio.height_ft:g}",
        "feet",
    )

    print(
        "Stone count:",
        len(test_placements),
    )

    print(
        "Score:",
        f"{score.overall_score:.1f}/100",
    )

    print(
        "Rating:",
        f"{score.rating:.1f}/10",
    )
