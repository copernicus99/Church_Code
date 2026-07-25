"""
=========================================================
pdf_output.py

Project:
    Artistic Patio Generator

Purpose:
    Create one multipage PDF containing the generated and
    rated patio patterns.

Responsibilities:
    - Create a single multipage PDF.
    - Add an optional cover page.
    - Add an optional pattern-ranking summary page.
    - Add an optional stone-size reference page.
    - Render each patio pattern on its own scaled page.
    - Preserve vector-quality stone outlines and text.
    - Add PDF metadata.
    - Add page numbers and footer text.
    - Support color and monochrome output.
    - Support landscape and portrait page layouts.
    - Verify that pattern figures are closed after saving.
    - Return information about the generated PDF.

The actual patio drawings are produced by renderer.py.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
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
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from optimizer import (
    OptimizationResult,
    OptimizedPattern,
)
from renderer import (
    PatioRenderer,
    RenderConfig,
    create_default_renderer,
    create_monochrome_renderer,
    format_dimension,
    stone_sort_key,
)
from scoring import display_category_name
from settings import (
    GRID_SIZE,
    PDF_FILENAME,
    STONE_LIBRARY,
    Patio,
    Stone,
)


# =========================================================
# Exceptions
# =========================================================

class PDFOutputError(Exception):
    """Base exception for PDF-output errors."""


class EmptyPatternCollectionError(PDFOutputError):
    """Raised when no patio patterns are supplied."""


class InvalidPDFConfiguration(PDFOutputError):
    """Raised when PDF settings are invalid."""


# =========================================================
# PDF configuration
# =========================================================

@dataclass(frozen=True)
class PDFConfig:
    """
    Controls the multipage patio-pattern PDF.

    output_filename:
        Default output file.

    title:
        Main document title.

    subtitle:
        Cover-page subtitle.

    author:
        PDF metadata author.

    subject:
        PDF metadata subject.

    keywords:
        PDF metadata keywords.

    include_cover_page:
        Add a title and project-summary page.

    include_summary_page:
        Add a table ranking all retained patterns.

    include_stone_reference_page:
        Add a page listing the twelve available stone sizes.

    include_pattern_pages:
        Add one full drawing page per pattern.

    include_page_numbers:
        Add page numbers to all pages.

    include_generation_summary:
        Add optimization statistics to the cover page.

    include_score_notes:
        Permit the renderer to display scoring notes.

    color_output:
        Use the color renderer. False uses monochrome output.

    sort_patterns_by_rank:
        Place the highest-rated pattern first.

    page_width_inches:
        PDF page width.

    page_height_inches:
        PDF page height.

    cover_title_font_size:
        Cover title font size.

    footer_font_size:
        Page-footer font size.

    ranking_rows_per_page:
        Number of summary table rows per page.

    dpi:
        Raster resolution for any rasterized elements.
        Stone drawings and text remain vector graphics in PDF.
    """

    output_filename: str = PDF_FILENAME

    title: str = "Artistic Patio Design Patterns"

    subtitle: str = (
        "Center-Out Stone Layouts with Artistic Ratings"
    )

    author: str = "Artistic Patio Generator"

    subject: str = (
        "Scaled patio stone patterns and artistic ratings"
    )

    keywords: Tuple[str, ...] = (
        "patio",
        "stone",
        "paver",
        "layout",
        "design",
        "pattern",
    )

    include_cover_page: bool = True

    include_summary_page: bool = True

    include_stone_reference_page: bool = True

    include_pattern_pages: bool = True

    include_page_numbers: bool = True

    include_generation_summary: bool = True

    include_score_notes: bool = True

    color_output: bool = True

    sort_patterns_by_rank: bool = True

    page_width_inches: float = 11.0

    page_height_inches: float = 8.5

    cover_title_font_size: float = 24.0

    footer_font_size: float = 7.0

    ranking_rows_per_page: int = 20

    dpi: int = 200

    creator: str = "Python Artistic Patio Generator"

    producer: str = "Matplotlib PdfPages"

    footer_text: str = "Artistic Patio Generator"

    def __post_init__(self) -> None:
        if not self.output_filename.strip():
            raise InvalidPDFConfiguration(
                "output_filename cannot be empty."
            )

        if self.page_width_inches <= 0:
            raise InvalidPDFConfiguration(
                "page_width_inches must be positive."
            )

        if self.page_height_inches <= 0:
            raise InvalidPDFConfiguration(
                "page_height_inches must be positive."
            )

        if self.cover_title_font_size <= 0:
            raise InvalidPDFConfiguration(
                "cover_title_font_size must be positive."
            )

        if self.footer_font_size <= 0:
            raise InvalidPDFConfiguration(
                "footer_font_size must be positive."
            )

        if self.ranking_rows_per_page <= 0:
            raise InvalidPDFConfiguration(
                "ranking_rows_per_page must be positive."
            )

        if self.dpi <= 0:
            raise InvalidPDFConfiguration(
                "dpi must be positive."
            )


# =========================================================
# PDF result
# =========================================================

@dataclass(frozen=True)
class PDFOutputResult:
    """Information about a generated PDF."""

    output_path: Path

    page_count: int

    pattern_count: int

    created_at: datetime

    file_size_bytes: int

    included_cover_page: bool

    included_summary_pages: int

    included_stone_reference_page: bool

    included_pattern_pages: int

    @property
    def file_size_kb(self) -> float:
        """Return the file size in kilobytes."""
        return self.file_size_bytes / 1024.0

    @property
    def file_size_mb(self) -> float:
        """Return the file size in megabytes."""
        return self.file_size_bytes / (
            1024.0 * 1024.0
        )


# =========================================================
# PDF generator
# =========================================================

class PatioPDFGenerator:
    """
    Generate a complete multipage patio-pattern PDF.

    Typical use:

        generator = PatioPDFGenerator()

        result = generator.create_from_optimization(
            optimization_result
        )

        print(result.output_path)
    """

    def __init__(
        self,
        config: Optional[PDFConfig] = None,
        *,
        renderer: Optional[PatioRenderer] = None,
    ) -> None:
        self.config = config or PDFConfig()

        if renderer is not None:
            self.renderer = renderer

        elif self.config.color_output:
            self.renderer = create_default_renderer()

        else:
            self.renderer = create_monochrome_renderer()

        self._synchronize_renderer_page_size()

    # -----------------------------------------------------
    # Main public methods
    # -----------------------------------------------------

    def create_from_optimization(
        self,
        optimization_result: OptimizationResult,
        *,
        output_filename: Optional[
            str | Path
        ] = None,
    ) -> PDFOutputResult:
        """
        Create a PDF from optimizer.OptimizationResult.
        """
        return self.create_pdf(
            patio=optimization_result.patio,
            patterns=optimization_result.patterns,
            optimization_result=optimization_result,
            output_filename=output_filename,
        )

    def create_pdf(
        self,
        *,
        patio: Patio,
        patterns: Sequence[OptimizedPattern],
        optimization_result: Optional[
            OptimizationResult
        ] = None,
        output_filename: Optional[
            str | Path
        ] = None,
    ) -> PDFOutputResult:
        """
        Create the complete multipage PDF.

        Each pattern page contains:
            - one scaled patio drawing;
            - overall rating;
            - component scores;
            - stone-size legend;
            - pattern metadata.
        """
        pattern_list = tuple(patterns)

        if (
            not pattern_list
            and self.config.include_pattern_pages
        ):
            raise EmptyPatternCollectionError(
                "No patio patterns were supplied."
            )

        if self.config.sort_patterns_by_rank:
            pattern_list = tuple(
                sorted(
                    pattern_list,
                    key=lambda pattern:
                        pattern.rank,
                )
            )

        output_path = self._resolve_output_path(
            output_filename
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        created_at = datetime.now()

        page_count = 0
        summary_page_count = 0
        pattern_page_count = 0

        with PdfPages(
            output_path,
            metadata=self._pdf_metadata(
                patio=patio,
                pattern_count=len(pattern_list),
                created_at=created_at,
            ),
        ) as pdf:
            if self.config.include_cover_page:
                figure = self._create_cover_page(
                    patio=patio,
                    patterns=pattern_list,
                    optimization_result=(
                        optimization_result
                    ),
                    created_at=created_at,
                )

                page_count += 1

                self._save_figure_page(
                    pdf=pdf,
                    figure=figure,
                    page_number=page_count,
                )

            if self.config.include_summary_page:
                summary_figures = (
                    self._create_summary_pages(
                        patio=patio,
                        patterns=pattern_list,
                    )
                )

                for figure in summary_figures:
                    page_count += 1
                    summary_page_count += 1

                    self._save_figure_page(
                        pdf=pdf,
                        figure=figure,
                        page_number=page_count,
                    )

            if (
                self.config
                .include_stone_reference_page
            ):
                figure = (
                    self._create_stone_reference_page()
                )

                page_count += 1

                self._save_figure_page(
                    pdf=pdf,
                    figure=figure,
                    page_number=page_count,
                )

            if self.config.include_pattern_pages:
                for pattern in pattern_list:
                    figure = self.renderer.render_pattern(
                        patio=patio,
                        pattern=pattern,
                    )

                    page_count += 1
                    pattern_page_count += 1

                    self._save_figure_page(
                        pdf=pdf,
                        figure=figure,
                        page_number=page_count,
                    )

        if not output_path.exists():
            raise PDFOutputError(
                "The PDF file was not created."
            )

        file_size = output_path.stat().st_size

        return PDFOutputResult(
            output_path=output_path,
            page_count=page_count,
            pattern_count=len(pattern_list),
            created_at=created_at,
            file_size_bytes=file_size,
            included_cover_page=(
                self.config.include_cover_page
            ),
            included_summary_pages=(
                summary_page_count
            ),
            included_stone_reference_page=(
                self.config
                .include_stone_reference_page
            ),
            included_pattern_pages=(
                pattern_page_count
            ),
        )

    # -----------------------------------------------------
    # Cover page
    # -----------------------------------------------------

    def _create_cover_page(
        self,
        *,
        patio: Patio,
        patterns: Sequence[OptimizedPattern],
        optimization_result: Optional[
            OptimizationResult
        ],
        created_at: datetime,
    ) -> Figure:
        """Create the document cover page."""
        figure = plt.figure(
            figsize=(
                self.config.page_width_inches,
                self.config.page_height_inches,
            ),
            dpi=self.config.dpi,
        )

        axes = figure.add_axes(
            [0.08, 0.08, 0.84, 0.84]
        )

        axes.axis("off")

        figure.patch.set_facecolor(
            "#FFFFFF"
        )

        axes.text(
            0.5,
            0.88,
            self.config.title,
            transform=axes.transAxes,
            ha="center",
            va="center",
            fontsize=(
                self.config.cover_title_font_size
            ),
            fontweight="bold",
            color="#252525",
        )

        axes.text(
            0.5,
            0.80,
            self.config.subtitle,
            transform=axes.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            color="#555555",
        )

        axes.plot(
            [0.20, 0.80],
            [0.755, 0.755],
            transform=axes.transAxes,
            color="#AFAFA8",
            linewidth=1.0,
        )

        patio_summary = (
            f"Patio size: "
            f"{format_dimension(patio.width_ft)} x "
            f"{format_dimension(patio.height_ft)} feet\n"
            f"Patio area: {patio.area:.2f} square feet\n"
            f"Grid resolution: {GRID_SIZE:g} foot\n"
            f"Retained patterns: {len(patterns)}"
        )

        axes.text(
            0.5,
            0.64,
            patio_summary,
            transform=axes.transAxes,
            ha="center",
            va="center",
            fontsize=12,
            color="#303030",
            linespacing=1.6,
        )

        if patterns:
            best_pattern = max(
                patterns,
                key=lambda pattern:
                    pattern.overall_score,
            )

            score_summary = (
                f"Highest-rated pattern: "
                f"#{best_pattern.rank}\n"
                f"Best score: "
                f"{best_pattern.overall_score:.1f}/100\n"
                f"Best rating: "
                f"{best_pattern.rating:.1f}/10"
            )

            axes.text(
                0.5,
                0.45,
                score_summary,
                transform=axes.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="#303030",
                linespacing=1.5,
            )

        if (
            self.config.include_generation_summary
            and optimization_result is not None
        ):
            stats = optimization_result.statistics

            generation_summary = (
                f"Generation attempts: "
                f"{stats.attempts_completed}\n"
                f"Complete layouts generated: "
                f"{stats.complete_layouts_generated}\n"
                f"Unique patterns retained: "
                f"{len(patterns)}\n"
                f"Optimization time: "
                f"{stats.elapsed_seconds:.1f} seconds"
            )

            axes.text(
                0.5,
                0.27,
                generation_summary,
                transform=axes.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
                color="#555555",
                linespacing=1.45,
            )

        axes.text(
            0.5,
            0.075,
            (
                "Generated "
                + created_at.strftime(
                    "%B %d, %Y at %I:%M %p"
                )
            ),
            transform=axes.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="#777777",
        )

        return figure

    # -----------------------------------------------------
    # Summary pages
    # -----------------------------------------------------

    def _create_summary_pages(
        self,
        *,
        patio: Patio,
        patterns: Sequence[OptimizedPattern],
    ) -> Tuple[Figure, ...]:
        """Create one or more ranked-pattern summary pages."""
        if not patterns:
            return ()

        rows_per_page = (
            self.config.ranking_rows_per_page
        )

        chunks = [
            patterns[
                index:index + rows_per_page
            ]
            for index in range(
                0,
                len(patterns),
                rows_per_page,
            )
        ]

        figures: List[Figure] = []

        total_pages = len(chunks)

        for page_index, chunk in enumerate(
            chunks,
            start=1,
        ):
            figures.append(
                self._create_single_summary_page(
                    patio=patio,
                    patterns=chunk,
                    page_index=page_index,
                    total_pages=total_pages,
                )
            )

        return tuple(figures)

    def _create_single_summary_page(
        self,
        *,
        patio: Patio,
        patterns: Sequence[OptimizedPattern],
        page_index: int,
        total_pages: int,
    ) -> Figure:
        """Create one ranking-summary page."""
        figure = plt.figure(
            figsize=(
                self.config.page_width_inches,
                self.config.page_height_inches,
            ),
            dpi=self.config.dpi,
        )

        axes = figure.add_axes(
            [0.05, 0.08, 0.90, 0.84]
        )

        axes.axis("off")

        figure.patch.set_facecolor(
            "#FFFFFF"
        )

        heading = "Pattern Ranking Summary"

        if total_pages > 1:
            heading += (
                f" - Page {page_index} "
                f"of {total_pages}"
            )

        axes.text(
            0.0,
            0.98,
            heading,
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=17,
            fontweight="bold",
            color="#252525",
        )

        axes.text(
            1.0,
            0.98,
            (
                f"Patio: "
                f"{format_dimension(patio.width_ft)} x "
                f"{format_dimension(patio.height_ft)} ft"
            ),
            transform=axes.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#555555",
        )

        columns = (
            ("Rank", 0.01),
            ("Pattern ID", 0.08),
            ("Score", 0.24),
            ("Rating", 0.32),
            ("Center", 0.41),
            ("Flow", 0.50),
            ("Joints", 0.59),
            ("Balance", 0.68),
            ("Border", 0.78),
            ("Stones", 0.89),
        )

        header_y = 0.88

        axes.add_patch(
            Rectangle(
                (0.0, header_y - 0.035),
                1.0,
                0.055,
                transform=axes.transAxes,
                facecolor="#E8E8E3",
                edgecolor="none",
            )
        )

        for label, x_position in columns:
            axes.text(
                x_position,
                header_y,
                label,
                transform=axes.transAxes,
                ha="left",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#222222",
            )

        row_height = 0.037

        current_y = header_y - 0.055

        for row_index, pattern in enumerate(
            patterns
        ):
            if row_index % 2 == 1:
                axes.add_patch(
                    Rectangle(
                        (
                            0.0,
                            current_y
                            - row_height / 2.0,
                        ),
                        1.0,
                        row_height,
                        transform=axes.transAxes,
                        facecolor="#F6F6F3",
                        edgecolor="none",
                    )
                )

            scores = (
                pattern.score.component_scores
            )

            values = (
                str(pattern.rank),
                pattern.pattern_id,
                f"{pattern.overall_score:.1f}",
                f"{pattern.rating:.1f}",
                format_score(
                    scores.get(
                        "center_weight"
                    )
                ),
                format_score(
                    scores.get(
                        "outward_flow"
                    )
                ),
                format_score(
                    scores.get(
                        "staggered_joints"
                    )
                ),
                format_score(
                    scores.get(
                        "visual_weight_balance"
                    )
                ),
                format_score(
                    scores.get(
                        "border_quality"
                    )
                ),
                str(pattern.stone_count),
            )

            for (
                (_, x_position),
                value,
            ) in zip(
                columns,
                values,
            ):
                axes.text(
                    x_position,
                    current_y,
                    value,
                    transform=axes.transAxes,
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color="#292929",
                )

            current_y -= row_height

        average_score = statistics_mean(
            pattern.overall_score
            for pattern in patterns
        )

        axes.text(
            0.0,
            0.055,
            (
                f"Average score on this page: "
                f"{average_score:.1f}/100"
            ),
            transform=axes.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#555555",
        )

        axes.text(
            1.0,
            0.055,
            (
                "Higher scores indicate stronger "
                "artistic and structural quality."
            ),
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#555555",
        )

        return figure

    # -----------------------------------------------------
    # Stone reference page
    # -----------------------------------------------------

    def _create_stone_reference_page(
        self,
    ) -> Figure:
        """Create a reference page for all twelve stone sizes."""
        figure = plt.figure(
            figsize=(
                self.config.page_width_inches,
                self.config.page_height_inches,
            ),
            dpi=self.config.dpi,
        )

        axes = figure.add_axes(
            [0.06, 0.08, 0.88, 0.84]
        )

        axes.axis("off")

        figure.patch.set_facecolor(
            "#FFFFFF"
        )

        axes.text(
            0.0,
            0.98,
            "Available Stone Sizes",
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=17,
            fontweight="bold",
            color="#252525",
        )

        axes.text(
            0.0,
            0.925,
            (
                "Dimensions are shown in feet. "
                "Non-square stones may be rotated."
            ),
            transform=axes.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            color="#555555",
        )

        stones = sorted(
            STONE_LIBRARY,
            key=lambda stone:
                stone_sort_key(stone.name),
        )

        columns = 4
        rows = math.ceil(
            len(stones) / columns
        )

        column_width = 0.235
        row_height = 0.245

        start_x = 0.01
        start_y = 0.82

        maximum_width_ft = max(
            max(
                stone.width_ft,
                stone.height_ft,
            )
            for stone in stones
        )

        for index, stone in enumerate(stones):
            column = index % columns
            row = index // columns

            x_base = (
                start_x
                + column * column_width
            )

            y_base = (
                start_y
                - row * row_height
            )

            box_width = 0.19
            box_height = 0.15

            axes.add_patch(
                Rectangle(
                    (
                        x_base,
                        y_base - box_height,
                    ),
                    box_width,
                    box_height,
                    transform=axes.transAxes,
                    facecolor="#FAFAF7",
                    edgecolor="#D0D0CB",
                    linewidth=0.8,
                )
            )

            display_width = (
                stone.width_ft
                / maximum_width_ft
                * box_width
                * 0.72
            )

            display_height = (
                stone.height_ft
                / maximum_width_ft
                * box_height
                * 0.72
            )

            stone_x = (
                x_base
                + (box_width - display_width)
                / 2.0
            )

            stone_y = (
                y_base
                - box_height
                + (
                    box_height
                    - display_height
                )
                / 2.0
            )

            color = self.renderer.stone_colors.get(
                stone.name,
                "#D8D3C5",
            )

            if not self.config.color_output:
                color = (
                    self.renderer
                    .config.monochrome_fill
                )

            axes.add_patch(
                Rectangle(
                    (
                        stone_x,
                        stone_y,
                    ),
                    display_width,
                    display_height,
                    transform=axes.transAxes,
                    facecolor=color,
                    edgecolor="#303030",
                    linewidth=1.0,
                )
            )

            axes.text(
                x_base + box_width / 2.0,
                y_base - box_height - 0.025,
                (
                    f"{format_dimension(stone.width_ft)} x "
                    f"{format_dimension(stone.height_ft)} ft"
                ),
                transform=axes.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                fontweight="bold",
                color="#252525",
            )

            rotation_text = (
                "Rotation allowed"
                if stone.allow_rotation
                else "Square - one orientation"
            )

            axes.text(
                x_base + box_width / 2.0,
                y_base - box_height - 0.055,
                rotation_text,
                transform=axes.transAxes,
                ha="center",
                va="top",
                fontsize=6.8,
                color="#666666",
            )

        axes.text(
            0.0,
            0.03,
            (
                "Internal calculations use a "
                f"{GRID_SIZE:g}-foot grid. "
                "PDF dimensions are displayed in actual feet."
            ),
            transform=axes.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#555555",
        )

        return figure

    # -----------------------------------------------------
    # Page saving and footer
    # -----------------------------------------------------

    def _save_figure_page(
        self,
        *,
        pdf: PdfPages,
        figure: Figure,
        page_number: int,
    ) -> None:
        """
        Add footer information, save the page, then close it.
        """
        if self.config.include_page_numbers:
            self._add_page_footer(
                figure=figure,
                page_number=page_number,
            )

        try:
            pdf.savefig(
                figure,
                dpi=self.config.dpi,
                facecolor=figure.get_facecolor(),
                edgecolor="none",
            )

        finally:
            plt.close(figure)

    def _add_page_footer(
        self,
        *,
        figure: Figure,
        page_number: int,
    ) -> None:
        """Add a small footer and page number."""
        figure.text(
            0.04,
            0.025,
            self.config.footer_text,
            ha="left",
            va="center",
            fontsize=self.config.footer_font_size,
            color="#777777",
        )

        figure.text(
            0.96,
            0.025,
            f"Page {page_number}",
            ha="right",
            va="center",
            fontsize=self.config.footer_font_size,
            color="#777777",
        )

    # -----------------------------------------------------
    # Metadata and configuration
    # -----------------------------------------------------

    def _pdf_metadata(
        self,
        *,
        patio: Patio,
        pattern_count: int,
        created_at: datetime,
    ) -> Dict[str, object]:
        """Return metadata written into the PDF document."""
        return {
            "Title": self.config.title,
            "Author": self.config.author,
            "Subject": (
                f"{self.config.subject}; "
                f"{format_dimension(patio.width_ft)} x "
                f"{format_dimension(patio.height_ft)} ft patio; "
                f"{pattern_count} pattern(s)"
            ),
            "Keywords": ", ".join(
                self.config.keywords
            ),
            "Creator": self.config.creator,
            "Producer": self.config.producer,
            "CreationDate": created_at,
            "ModDate": created_at,
        }

    def _resolve_output_path(
        self,
        filename: Optional[str | Path],
    ) -> Path:
        """Resolve and validate the output PDF path."""
        selected = (
            Path(filename)
            if filename is not None
            else Path(
                self.config.output_filename
            )
        )

        if selected.suffix.lower() != ".pdf":
            selected = selected.with_suffix(
                ".pdf"
            )

        return selected.expanduser().resolve()

    def _synchronize_renderer_page_size(
        self,
    ) -> None:
        """
        Ensure pattern figures use the same page dimensions as
        the multipage PDF.
        """
        current = self.renderer.config

        if (
            math.isclose(
                current.figure_width_inches,
                self.config.page_width_inches,
            )
            and math.isclose(
                current.figure_height_inches,
                self.config.page_height_inches,
            )
            and current.dpi == self.config.dpi
        ):
            return

        updated_config = RenderConfig(
            figure_width_inches=(
                self.config.page_width_inches
            ),
            figure_height_inches=(
                self.config.page_height_inches
            ),
            drawing_margin_ft=(
                current.drawing_margin_ft
            ),
            show_stone_labels=(
                current.show_stone_labels
            ),
            show_placement_ids=(
                current.show_placement_ids
            ),
            show_rotation_marker=(
                current.show_rotation_marker
            ),
            show_grid=current.show_grid,
            show_minor_grid=(
                current.show_minor_grid
            ),
            show_axes=current.show_axes,
            show_dimensions=(
                current.show_dimensions
            ),
            show_score_panel=(
                current.show_score_panel
            ),
            show_legend=current.show_legend,
            show_pattern_metadata=(
                current.show_pattern_metadata
            ),
            equal_aspect=current.equal_aspect,
            stone_edge_width=(
                current.stone_edge_width
            ),
            patio_edge_width=(
                current.patio_edge_width
            ),
            label_font_size=(
                current.label_font_size
            ),
            minimum_label_font_size=(
                current.minimum_label_font_size
            ),
            title_font_size=(
                current.title_font_size
            ),
            score_font_size=(
                current.score_font_size
            ),
            legend_font_size=(
                current.legend_font_size
            ),
            label_dimensions_in_feet=(
                current
                .label_dimensions_in_feet
            ),
            include_units_in_stone_labels=(
                current
                .include_units_in_stone_labels
            ),
            color_by_stone_type=(
                current.color_by_stone_type
            ),
            monochrome=current.monochrome,
            monochrome_fill=(
                current.monochrome_fill
            ),
            patio_background=(
                current.patio_background
            ),
            patio_edge_color=(
                current.patio_edge_color
            ),
            stone_edge_color=(
                current.stone_edge_color
            ),
            grid_color=current.grid_color,
            text_color=current.text_color,
            transparent_background=(
                current.transparent_background
            ),
            dpi=self.config.dpi,
        )

        self.renderer = PatioRenderer(
            config=updated_config,
            stone_colors=(
                self.renderer.stone_colors
            ),
        )


# =========================================================
# Convenience functions
# =========================================================

def create_default_pdf_generator(
    *,
    output_filename: str = PDF_FILENAME,
) -> PatioPDFGenerator:
    """Create the recommended full-color PDF generator."""
    return PatioPDFGenerator(
        config=PDFConfig(
            output_filename=output_filename,
            title="Artistic Patio Design Patterns",
            subtitle=(
                "Center-Out Stone Layouts "
                "with Artistic Ratings"
            ),
            include_cover_page=True,
            include_summary_page=True,
            include_stone_reference_page=True,
            include_pattern_pages=True,
            include_page_numbers=True,
            include_generation_summary=True,
            include_score_notes=True,
            color_output=True,
            sort_patterns_by_rank=True,
            page_width_inches=11.0,
            page_height_inches=8.5,
            ranking_rows_per_page=20,
            dpi=200,
        ),
        renderer=create_default_renderer(),
    )


def create_monochrome_pdf_generator(
    *,
    output_filename: str = (
        "patio_design_patterns_monochrome.pdf"
    ),
) -> PatioPDFGenerator:
    """Create a printer-friendly monochrome PDF generator."""
    return PatioPDFGenerator(
        config=PDFConfig(
            output_filename=output_filename,
            title=(
                "Artistic Patio Design Patterns"
            ),
            subtitle=(
                "Printer-Friendly Monochrome Edition"
            ),
            include_cover_page=True,
            include_summary_page=True,
            include_stone_reference_page=True,
            include_pattern_pages=True,
            include_page_numbers=True,
            include_generation_summary=True,
            include_score_notes=True,
            color_output=False,
            sort_patterns_by_rank=True,
            page_width_inches=11.0,
            page_height_inches=8.5,
            ranking_rows_per_page=20,
            dpi=200,
        ),
        renderer=create_monochrome_renderer(),
    )


def export_optimization_result(
    optimization_result: OptimizationResult,
    *,
    output_filename: str | Path = PDF_FILENAME,
    monochrome: bool = False,
) -> PDFOutputResult:
    """
    Convenience function for creating a PDF in one call.
    """
    generator = (
        create_monochrome_pdf_generator(
            output_filename=str(
                output_filename
            )
        )
        if monochrome
        else create_default_pdf_generator(
            output_filename=str(
                output_filename
            )
        )
    )

    return generator.create_from_optimization(
        optimization_result
    )


def format_score(
    value: Optional[float],
) -> str:
    """Format an optional component score."""
    if value is None:
        return "-"

    return f"{float(value):.0f}"


def statistics_mean(
    values: Iterable[float],
) -> float:
    """Return a mean without requiring a second import."""
    value_list = list(values)

    if not value_list:
        return 0.0

    return sum(value_list) / len(
        value_list
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    from geometry import (
        GridRectangle,
        StonePlacement,
    )
    from optimizer import (
        OptimizationStatistics,
        OptimizedPattern,
        OptimizerScore,
    )
    from placement import (
        PlacementResult,
        PlacementStatistics,
    )
    from constraints import LayoutState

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
    )

    placement_statistics = (
        PlacementStatistics()
    )

    placement_statistics.finish()

    placement_result = PlacementResult(
        completed=False,
        layout=LayoutState(
            patio=test_patio,
            placements=list(
                test_placements
            ),
        ),
        statistics=placement_statistics,
        random_seed=12345,
        message="Test layout.",
    )

    test_score = OptimizerScore(
        overall_score=84.6,
        rating=8.46,
        component_scores={
            "center_weight": 91.0,
            "outward_flow": 84.0,
            "staggered_joints": 88.0,
            "pattern_variety": 78.0,
            "natural_transitions": 82.0,
            "visual_weight_balance": 86.0,
            "border_quality": 79.0,
            "orientation_variety": 81.0,
            "small_stone_distribution": 76.0,
        },
        penalties={},
        notes=(
            "No four-stone corner meetings were detected.",
            "No identical-size stones share an edge.",
        ),
    )

    test_pattern = OptimizedPattern(
        rank=1,
        pattern_id="TEST00000001",
        seed=12345,
        placements=test_placements,
        score=test_score,
        placement_result=placement_result,
        exact_signature="test-exact",
        structural_signature="test-structure",
        generation_attempt=1,
        generation_seconds=0.25,
    )

    optimization_statistics = (
        OptimizationStatistics(
            attempts_requested=1,
            attempts_completed=1,
            complete_layouts_generated=0,
            accepted_unique_patterns=1,
        )
    )

    optimization_statistics.finish()

    test_result = OptimizationResult(
        patio=test_patio,
        patterns=(test_pattern,),
        rejected=(),
        statistics=optimization_statistics,
        requested_pattern_count=1,
    )

    generator = create_default_pdf_generator(
        output_filename=(
            "pdf_output_test.pdf"
        )
    )

    result = (
        generator.create_from_optimization(
            test_result
        )
    )

    print("PDF output module test")
    print("-" * 60)

    print(
        "Output:",
        result.output_path,
    )

    print(
        "Pages:",
        result.page_count,
    )

    print(
        "Patterns:",
        result.pattern_count,
    )

    print(
        "File size:",
        f"{result.file_size_kb:.1f} KB",
    )
