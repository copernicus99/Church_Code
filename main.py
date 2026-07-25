"""
=========================================================
main.py

Project:
    Artistic Patio Generator

Purpose:
    Main application entry point.

Responsibilities:
    - Read patio dimensions from command-line arguments or prompts.
    - Validate patio dimensions.
    - Configure pattern generation and optimization.
    - Generate and rate artistic patio layouts.
    - Retain the best unique patterns.
    - Create one multipage scaled PDF.
    - Display a final generation summary.
    - Handle expected errors cleanly.

Example commands:

    Interactive:
        python main.py

    Supply patio dimensions:
        python main.py --width 12 --height 10.5

    Generate 20 patterns with a repeatable seed:
        python main.py --width 12 --height 10.5 --seed 5000

    Create monochrome PDF:
        python main.py --width 12 --height 10.5 --monochrome

    Faster test:
        python main.py --width 6 --height 5 --patterns 3 \
            --attempts 15 --seconds-per-attempt 10

=========================================================
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import traceback
from typing import Optional, Sequence

from constraints import (
    ConstraintConfig,
    ConstraintEngine,
)
from inventory import (
    StoneInventory,
    create_default_inventory,
)
from optimizer import (
    OptimizationError,
    OptimizationResult,
    OptimizerConfig,
    PatternOptimizer,
)
from pdf_output import (
    PDFConfig,
    PDFOutputError,
    PDFOutputResult,
    PatioPDFGenerator,
)
from placement import PlacementConfig
from renderer import (
    create_default_renderer,
    create_monochrome_renderer,
)
from scoring import create_default_scorer
from settings import (
    GRID_SIZE,
    NUMBER_OF_PATTERNS,
    PDF_FILENAME,
    Patio,
)
from spiral import (
    SpiralGenerator,
    alternate_spiral_config,
)


# =========================================================
# Application constants
# =========================================================

APPLICATION_NAME = "Artistic Patio Generator"

APPLICATION_VERSION = "1.0"

DEFAULT_ATTEMPTS_PER_PATTERN = 15

DEFAULT_SECONDS_PER_ATTEMPT = 90.0

DEFAULT_MAXIMUM_NODES = 500_000

DEFAULT_MAXIMUM_BACKTRACKS = 250_000

DEFAULT_SIMILARITY_THRESHOLD = 0.92


# =========================================================
# Exceptions
# =========================================================

class ApplicationError(Exception):
    """Base exception for main-application errors."""


class UserInputError(ApplicationError):
    """Raised when supplied patio dimensions are invalid."""


# =========================================================
# Command-line arguments
# =========================================================

def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="patio-generator",
        description=(
            "Generate, rate, and export artistic rectangular "
            "patio stone patterns."
        ),
        formatter_class=(
            argparse.ArgumentDefaultsHelpFormatter
        ),
    )

    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help="Patio width in feet.",
    )

    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help="Patio height in feet.",
    )

    parser.add_argument(
        "--patterns",
        type=int,
        default=NUMBER_OF_PATTERNS,
        help="Number of final ranked patterns to retain.",
    )

    parser.add_argument(
        "--attempts",
        type=int,
        default=None,
        help=(
            "Maximum number of independent generation attempts. "
            "When omitted, the application uses patterns multiplied "
            "by attempts-per-pattern."
        ),
    )

    parser.add_argument(
        "--attempts-per-pattern",
        type=int,
        default=DEFAULT_ATTEMPTS_PER_PATTERN,
        help=(
            "Generation attempts allowed for each requested "
            "final pattern."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Base random seed. Supply a value to make generation "
            "repeatable."
        ),
    )

    parser.add_argument(
        "--output",
        type=str,
        default=PDF_FILENAME,
        help="Output PDF filename.",
    )

    parser.add_argument(
        "--monochrome",
        action="store_true",
        help="Create a printer-friendly monochrome PDF.",
    )

    parser.add_argument(
        "--seconds-per-attempt",
        type=float,
        default=DEFAULT_SECONDS_PER_ATTEMPT,
        help="Maximum search time for each generation attempt.",
    )

    parser.add_argument(
        "--maximum-nodes",
        type=int,
        default=DEFAULT_MAXIMUM_NODES,
        help="Maximum recursive search nodes per attempt.",
    )

    parser.add_argument(
        "--maximum-backtracks",
        type=int,
        default=DEFAULT_MAXIMUM_BACKTRACKS,
        help="Maximum backtracks per attempt.",
    )

    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=(
            "Layouts at or above this similarity are treated "
            "as near-duplicates."
        ),
    )

    parser.add_argument(
        "--minimum-score",
        type=float,
        default=None,
        help=(
            "Optional minimum artistic score required for a "
            "pattern to be retained."
        ),
    )

    parser.add_argument(
        "--early-stop-score",
        type=float,
        default=82.0,
        help=(
            "Stop early when all requested patterns reach at "
            "least this score."
        ),
    )

    parser.add_argument(
        "--no-cover",
        action="store_true",
        help="Do not include a PDF cover page.",
    )

    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Do not include the ranking-summary page.",
    )

    parser.add_argument(
        "--no-stone-reference",
        action="store_true",
        help="Do not include the stone-size reference page.",
    )

    parser.add_argument(
        "--show-grid",
        action="store_true",
        help="Show whole-foot grid lines on pattern drawings.",
    )

    parser.add_argument(
        "--show-half-foot-grid",
        action="store_true",
        help="Show half-foot grid lines on pattern drawings.",
    )

    parser.add_argument(
        "--show-placement-ids",
        action="store_true",
        help="Display the unique ID of each stone.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed error information.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=(
            f"{APPLICATION_NAME} "
            f"{APPLICATION_VERSION}"
        ),
    )

    return parser


# =========================================================
# Patio input
# =========================================================

def resolve_patio(
    width: Optional[float],
    height: Optional[float],
) -> Patio:
    """
    Return a validated Patio.

    If width and height are not supplied, prompt interactively.
    """
    if width is None and height is None:
        return prompt_for_patio()

    if width is None or height is None:
        raise UserInputError(
            "Both --width and --height must be supplied together."
        )

    validate_dimension(
        width,
        "Patio width",
    )

    validate_dimension(
        height,
        "Patio height",
    )

    return Patio(
        width_ft=width,
        height_ft=height,
    )


def prompt_for_patio() -> Patio:
    """Prompt repeatedly until valid patio dimensions are entered."""
    print()
    print(APPLICATION_NAME)
    print("=" * len(APPLICATION_NAME))
    print(
        "Enter rectangular patio dimensions in feet."
    )
    print(
        f"Dimensions must be multiples of "
        f"{GRID_SIZE:g} foot."
    )
    print()

    while True:
        try:
            width_text = input(
                "Patio width in feet: "
            ).strip()

            height_text = input(
                "Patio height in feet: "
            ).strip()

            width = float(width_text)
            height = float(height_text)

            validate_dimension(
                width,
                "Patio width",
            )

            validate_dimension(
                height,
                "Patio height",
            )

            return Patio(
                width_ft=width,
                height_ft=height,
            )

        except (
            ValueError,
            UserInputError,
        ) as exc:
            print()
            print(f"Invalid dimensions: {exc}")
            print("Please try again.")
            print()


def validate_dimension(
    value: float,
    label: str,
) -> None:
    """Validate one patio dimension."""
    if value <= 0:
        raise UserInputError(
            f"{label} must be greater than zero."
        )

    grid_units = value / GRID_SIZE

    if abs(
        grid_units - round(grid_units)
    ) > 1e-9:
        raise UserInputError(
            f"{label} must be a multiple of "
            f"{GRID_SIZE:g} foot."
        )


# =========================================================
# Configuration factories
# =========================================================

def create_constraint_engine() -> ConstraintEngine:
    """
    Create the application constraint engine.

    Fundamental construction rules remain hard constraints.
    Long seams and full-length joint alignments are warnings,
    allowing scoring.py to rate them instead of causing excessive
    recursive backtracking.
    """
    return ConstraintEngine(
        ConstraintConfig(
            prohibit_same_type_edge_adjacency=True,
            prohibit_four_stone_meetings=True,
            require_connected_growth=True,

            max_straight_seam_grid=12,
            prohibit_full_length_joint_alignment=True,

            max_border_contact_ratio=1.0,

            reject_single_cell_gaps=True,
            reject_enclosed_empty_regions=False,

            collect_all_issues=False,

            long_seam_is_error=False,
            full_length_alignment_is_error=False,
            excessive_border_contact_is_error=False,

            narrow_gap_is_error=True,
            enclosed_region_is_error=True,
        )
    )


def create_optimizer(
    patio: Patio,
    args: argparse.Namespace,
) -> PatternOptimizer:
    """Create the configured patio-pattern optimizer."""
    optimizer_config = OptimizerConfig(
        patterns_to_keep=args.patterns,

        maximum_attempts=args.attempts,

        attempts_per_requested_pattern=(
            args.attempts_per_pattern
        ),

        require_complete_layouts=True,
        validate_completed_layouts=True,

        reject_exact_duplicates=True,
        reject_similar_patterns=True,

        similarity_threshold=(
            args.similarity_threshold
        ),

        minimum_score=args.minimum_score,

        base_seed=args.seed,

        keep_candidate_multiplier=5,

        stop_when_enough_high_quality_patterns=True,

        early_stop_minimum_score=(
            args.early_stop_score
        ),

        placement_seconds_per_attempt=(
            args.seconds_per_attempt
        ),

        placement_nodes_per_attempt=(
            args.maximum_nodes
        ),

        placement_backtracks_per_attempt=(
            args.maximum_backtracks
        ),

        progress_interval=1,
    )

    return PatternOptimizer(
        patio=patio,
        config=optimizer_config,
        inventory=create_default_inventory(),
        constraint_engine=create_constraint_engine(),
        scorer=create_default_scorer(),
        progress_callback=console_progress,
    )


def create_pdf_generator(
    args: argparse.Namespace,
) -> PatioPDFGenerator:
    """Create the configured multipage PDF generator."""
    if args.monochrome:
        renderer = create_monochrome_renderer()
    else:
        renderer = create_default_renderer()

    renderer_config = replace(
        renderer.config,
        show_grid=(
            args.show_grid
            or args.show_half_foot_grid
        ),
        show_minor_grid=(
            args.show_half_foot_grid
        ),
        show_placement_ids=(
            args.show_placement_ids
        ),
    )

    renderer = type(renderer)(
        config=renderer_config,
        stone_colors=renderer.stone_colors,
    )

    pdf_config = PDFConfig(
        output_filename=args.output,

        title="Artistic Patio Design Patterns",

        subtitle=(
            "Center-Out Stone Layouts "
            "with Artistic Ratings"
        ),

        author="Artistic Patio Generator",

        subject=(
            "Scaled rectangular patio stone patterns "
            "and artistic ratings"
        ),

        include_cover_page=not args.no_cover,

        include_summary_page=not args.no_summary,

        include_stone_reference_page=(
            not args.no_stone_reference
        ),

        include_pattern_pages=True,

        include_page_numbers=True,

        include_generation_summary=True,

        include_score_notes=True,

        color_output=not args.monochrome,

        sort_patterns_by_rank=True,

        page_width_inches=11.0,

        page_height_inches=8.5,

        ranking_rows_per_page=20,

        dpi=200,

        footer_text=APPLICATION_NAME,
    )

    return PatioPDFGenerator(
        config=pdf_config,
        renderer=renderer,
    )


# =========================================================
# Application workflow
# =========================================================

def run_application(
    args: argparse.Namespace,
) -> int:
    """
    Run the complete patio-generation application.

    Returns a process exit code.
    """
    validate_arguments(args)

    patio = resolve_patio(
        width=args.width,
        height=args.height,
    )

    print_project_summary(
        patio=patio,
        args=args,
    )

    optimizer = create_optimizer(
        patio=patio,
        args=args,
    )

    print()
    print("Generating patio patterns")
    print("-" * 72)

    optimization_result = optimizer.optimize()

    print()
    print_optimization_summary(
        optimization_result
    )

    if not optimization_result.patterns:
        print()
        print(
            "No complete patterns were retained. "
            "Try increasing --attempts, "
            "--seconds-per-attempt, or the search limits."
        )

        return 2

    pdf_generator = create_pdf_generator(
        args
    )

    print()
    print("Creating scaled PDF")
    print("-" * 72)

    pdf_result = (
        pdf_generator.create_from_optimization(
            optimization_result,
            output_filename=args.output,
        )
    )

    print_pdf_summary(
        pdf_result
    )

    print_ranked_patterns(
        optimization_result
    )

    return 0


# =========================================================
# Validation
# =========================================================

def validate_arguments(
    args: argparse.Namespace,
) -> None:
    """Validate command-line options."""
    if args.patterns <= 0:
        raise UserInputError(
            "--patterns must be greater than zero."
        )

    if (
        args.attempts is not None
        and args.attempts <= 0
    ):
        raise UserInputError(
            "--attempts must be greater than zero."
        )

    if args.attempts_per_pattern <= 0:
        raise UserInputError(
            "--attempts-per-pattern must be greater than zero."
        )

    if args.seconds_per_attempt <= 0:
        raise UserInputError(
            "--seconds-per-attempt must be greater than zero."
        )

    if args.maximum_nodes <= 0:
        raise UserInputError(
            "--maximum-nodes must be greater than zero."
        )

    if args.maximum_backtracks <= 0:
        raise UserInputError(
            "--maximum-backtracks must be greater than zero."
        )

    if not 0.0 <= args.similarity_threshold <= 1.0:
        raise UserInputError(
            "--similarity-threshold must be between 0 and 1."
        )

    if (
        args.minimum_score is not None
        and not 0.0 <= args.minimum_score <= 100.0
    ):
        raise UserInputError(
            "--minimum-score must be between 0 and 100."
        )

    if not 0.0 <= args.early_stop_score <= 100.0:
        raise UserInputError(
            "--early-stop-score must be between 0 and 100."
        )


# =========================================================
# Console reporting
# =========================================================

def console_progress(
    attempt_number: int,
    maximum_attempts: int,
    accepted_count: int,
) -> None:
    """Display generation progress on one updating line."""
    percent = (
        attempt_number
        / maximum_attempts
        * 100.0
    )

    message = (
        f"\rAttempt "
        f"{attempt_number:4d}/"
        f"{maximum_attempts:4d} "
        f"({percent:5.1f}%) | "
        f"Unique patterns retained: "
        f"{accepted_count:3d}"
    )

    print(
        message,
        end="",
        flush=True,
    )

    if attempt_number == maximum_attempts:
        print()


def print_project_summary(
    *,
    patio: Patio,
    args: argparse.Namespace,
) -> None:
    """Display the selected project settings."""
    maximum_attempts = (
        args.attempts
        if args.attempts is not None
        else (
            args.patterns
            * args.attempts_per_pattern
        )
    )

    print()
    print("Project settings")
    print("-" * 72)

    print(
        f"Patio size:             "
        f"{format_number(patio.width_ft)} x "
        f"{format_number(patio.height_ft)} feet"
    )

    print(
        f"Patio area:             "
        f"{patio.area:.2f} square feet"
    )

    print(
        f"Internal grid:          "
        f"{patio.width_grid} x "
        f"{patio.height_grid} cells"
    )

    print(
        f"Grid resolution:        "
        f"{GRID_SIZE:g} foot"
    )

    print(
        f"Patterns requested:     "
        f"{args.patterns}"
    )

    print(
        f"Maximum attempts:       "
        f"{maximum_attempts}"
    )

    print(
        f"Time per attempt:       "
        f"{args.seconds_per_attempt:g} seconds"
    )

    print(
        f"Base random seed:       "
        f"{args.seed if args.seed is not None else 'Random'}"
    )

    print(
        f"PDF output:             "
        f"{Path(args.output).with_suffix('.pdf')}"
    )

    print(
        f"PDF style:              "
        f"{'Monochrome' if args.monochrome else 'Color'}"
    )


def print_optimization_summary(
    result: OptimizationResult,
) -> None:
    """Display optimization statistics."""
    stats = result.statistics

    print()
    print("Optimization results")
    print("-" * 72)

    print(
        f"Attempts completed:     "
        f"{stats.attempts_completed}"
    )

    print(
        f"Complete layouts:       "
        f"{stats.complete_layouts_generated}"
    )

    print(
        f"Incomplete layouts:     "
        f"{stats.incomplete_layouts_generated}"
    )

    print(
        f"Exact duplicates:       "
        f"{stats.exact_duplicates_rejected}"
    )

    print(
        f"Similar layouts:        "
        f"{stats.similar_patterns_rejected}"
    )

    print(
        f"Invalid layouts:        "
        f"{stats.invalid_layouts_rejected}"
    )

    print(
        f"Unique patterns kept:   "
        f"{result.pattern_count}"
    )

    print(
        f"Search nodes visited:   "
        f"{stats.total_nodes_visited:,}"
    )

    print(
        f"Backtracks:             "
        f"{stats.total_backtracks:,}"
    )

    print(
        f"Candidates tested:      "
        f"{stats.total_candidate_placements_tested:,}"
    )

    print(
        f"Optimization time:      "
        f"{stats.elapsed_seconds:.2f} seconds"
    )

    if result.average_score is not None:
        print(
            f"Average retained score: "
            f"{result.average_score:.2f}/100"
        )

    if result.score_range is not None:
        minimum, maximum = (
            result.score_range
        )

        print(
            f"Retained score range:   "
            f"{minimum:.2f}–{maximum:.2f}"
        )


def print_pdf_summary(
    result: PDFOutputResult,
) -> None:
    """Display generated PDF information."""
    print(
        f"PDF created:            "
        f"{result.output_path}"
    )

    print(
        f"PDF pages:              "
        f"{result.page_count}"
    )

    print(
        f"Pattern pages:          "
        f"{result.included_pattern_pages}"
    )

    print(
        f"PDF file size:          "
        f"{result.file_size_mb:.2f} MB"
    )


def print_ranked_patterns(
    result: OptimizationResult,
) -> None:
    """Display the final ranked pattern list."""
    print()
    print("Final pattern rankings")
    print("-" * 72)

    print(
        f"{'Rank':<7}"
        f"{'Pattern ID':<16}"
        f"{'Score':<12}"
        f"{'Rating':<12}"
        f"{'Stones':<10}"
        f"{'Seed'}"
    )

    print("-" * 72)

    for pattern in result.patterns:
        print(
            f"{pattern.rank:<7}"
            f"{pattern.pattern_id:<16}"
            f"{pattern.overall_score:<12.2f}"
            f"{pattern.rating:<12.2f}"
            f"{pattern.stone_count:<10}"
            f"{pattern.seed}"
        )


def format_number(
    value: float,
) -> str:
    """Format a number without unnecessary trailing zeros."""
    if abs(
        value - round(value)
    ) < 1e-9:
        return str(
            int(round(value))
        )

    return (
        f"{value:.2f}"
        .rstrip("0")
        .rstrip(".")
    )


# =========================================================
# Entry point
# =========================================================

def main(
    argv: Optional[Sequence[str]] = None,
) -> int:
    """Parse arguments and run the application."""
    parser = build_argument_parser()

    args = parser.parse_args(argv)

    try:
        return run_application(args)

    except KeyboardInterrupt:
        print()
        print()
        print("Generation cancelled by the user.")

        return 130

    except (
        UserInputError,
        OptimizationError,
        PDFOutputError,
    ) as exc:
        print()
        print(
            f"Error: {exc}",
            file=sys.stderr,
        )

        if args.verbose:
            traceback.print_exc()

        return 1

    except Exception as exc:
        print()
        print(
            "An unexpected error occurred:",
            str(exc),
            file=sys.stderr,
        )

        if args.verbose:
            traceback.print_exc()
        else:
            print(
                "Run again with --verbose for "
                "technical details.",
                file=sys.stderr,
            )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
