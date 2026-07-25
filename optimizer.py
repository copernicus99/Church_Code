"""
=========================================================
optimizer.py

Project:
    Artistic Patio Generator

Purpose:
    Generate, evaluate, deduplicate, and rank patio layouts.

Responsibilities:
    - Run many independent placement attempts.
    - Vary random seeds and spiral configurations.
    - Score completed patio layouts.
    - Reject invalid and incomplete layouts when configured.
    - Remove exact duplicate patterns.
    - Reduce visually similar patterns.
    - Retain the highest-rated patterns.
    - Return the best twenty patterns with metadata.
    - Provide progress and search statistics.

The final scoring logic belongs in scoring.py. Until that
module is available, optimizer.py uses a compatible fallback
scorer so the application can still be tested.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import random
import statistics
import time
from typing import (
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

from constraints import (
    ConstraintEngine,
    ConstraintResult,
    create_default_constraint_engine,
)
from geometry import (
    GridPoint,
    StonePlacement,
    border_contact_length_grid,
    edge_adjacent_pairs,
    four_stone_meeting_points,
    layout_center_of_area,
    longest_continuous_seam_grid,
    same_type_edge_adjacent_pairs,
    shared_seam_segments,
    total_covered_area_grid,
    visual_balance_offset,
)
from inventory import (
    StoneInventory,
    create_default_inventory,
)
from placement import (
    PatioPlacementEngine,
    PlacementConfig,
    PlacementResult,
)
from settings import NUMBER_OF_PATTERNS, Patio
from spiral import (
    SpiralGenerator,
    alternate_spiral_config,
)


# =========================================================
# Exceptions
# =========================================================

class OptimizationError(Exception):
    """Base exception for optimizer errors."""


class NoValidPatternsError(OptimizationError):
    """Raised when no valid layouts can be generated."""


# =========================================================
# Scoring interface
# =========================================================

class ScorerProtocol(Protocol):
    """
    Interface expected from scoring.PatioScorer.

    The future scoring.py module should provide a score_layout()
    method returning either:

        LayoutScore

    or another object with:

        overall_score
        component_scores
        rating
    """

    def score_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> object:
        ...


# =========================================================
# Score result
# =========================================================

@dataclass(frozen=True)
class OptimizerScore:
    """
    Normalized score representation used by the optimizer.

    All component values should preferably be in the range
    0 through 100.

    overall_score:
        Weighted total from 0 through 100.

    rating:
        Human-readable rating from 0 through 10.

    component_scores:
        Named score categories.

    penalties:
        Named deductions or undesirable feature measurements.
    """

    overall_score: float

    rating: float

    component_scores: Mapping[str, float]

    penalties: Mapping[str, float] = field(
        default_factory=dict
    )

    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.overall_score):
            raise ValueError(
                "overall_score must be finite."
            )

        if not math.isfinite(self.rating):
            raise ValueError(
                "rating must be finite."
            )


# =========================================================
# Optimized pattern
# =========================================================

@dataclass(frozen=True)
class OptimizedPattern:
    """One completed, scored, and ranked patio pattern."""

    rank: int

    pattern_id: str

    seed: Optional[int]

    placements: Tuple[StonePlacement, ...]

    score: OptimizerScore

    placement_result: PlacementResult

    exact_signature: str

    structural_signature: str

    generation_attempt: int

    generation_seconds: float

    @property
    def overall_score(self) -> float:
        return self.score.overall_score

    @property
    def rating(self) -> float:
        return self.score.rating

    @property
    def stone_count(self) -> int:
        return len(self.placements)


# =========================================================
# Rejected candidate
# =========================================================

@dataclass(frozen=True)
class RejectedCandidate:
    """Metadata describing one rejected generation attempt."""

    attempt_number: int

    seed: Optional[int]

    reason: str

    completed: bool

    coverage_ratio: float

    generation_seconds: float


# =========================================================
# Optimization statistics
# =========================================================

@dataclass
class OptimizationStatistics:
    """Statistics for an entire optimization run."""

    start_time: float = field(
        default_factory=time.perf_counter
    )

    finish_time: Optional[float] = None

    attempts_requested: int = 0

    attempts_completed: int = 0

    complete_layouts_generated: int = 0

    incomplete_layouts_generated: int = 0

    invalid_layouts_rejected: int = 0

    exact_duplicates_rejected: int = 0

    similar_patterns_rejected: int = 0

    score_threshold_rejections: int = 0

    accepted_unique_patterns: int = 0

    total_nodes_visited: int = 0

    total_backtracks: int = 0

    total_candidate_placements_tested: int = 0

    @property
    def elapsed_seconds(self) -> float:
        ending = (
            self.finish_time
            if self.finish_time is not None
            else time.perf_counter()
        )

        return ending - self.start_time

    def finish(self) -> None:
        self.finish_time = time.perf_counter()


# =========================================================
# Optimization result
# =========================================================

@dataclass(frozen=True)
class OptimizationResult:
    """Complete result returned by PatternOptimizer.optimize()."""

    patio: Patio

    patterns: Tuple[OptimizedPattern, ...]

    rejected: Tuple[RejectedCandidate, ...]

    statistics: OptimizationStatistics

    requested_pattern_count: int

    @property
    def pattern_count(self) -> int:
        return len(self.patterns)

    @property
    def completed_request(self) -> bool:
        return (
            len(self.patterns)
            >= self.requested_pattern_count
        )

    @property
    def best_pattern(self) -> Optional[OptimizedPattern]:
        return self.patterns[0] if self.patterns else None

    @property
    def average_score(self) -> Optional[float]:
        if not self.patterns:
            return None

        return statistics.mean(
            pattern.overall_score
            for pattern in self.patterns
        )

    @property
    def score_range(self) -> Optional[Tuple[float, float]]:
        if not self.patterns:
            return None

        scores = [
            pattern.overall_score
            for pattern in self.patterns
        ]

        return min(scores), max(scores)


# =========================================================
# Optimizer configuration
# =========================================================

@dataclass(frozen=True)
class OptimizerConfig:
    """
    Controls candidate generation and pattern selection.

    patterns_to_keep:
        Number of final ranked patterns.

    maximum_attempts:
        Maximum independent placement attempts.

    attempts_per_requested_pattern:
        Used when maximum_attempts is None.

    require_complete_layouts:
        Reject partial placement results.

    validate_completed_layouts:
        Run constraints.py final validation before scoring.

    reject_exact_duplicates:
        Eliminate patterns with identical stone placements.

    reject_similar_patterns:
        Eliminate layouts whose structure is too similar.

    similarity_threshold:
        Value from 0 to 1. A candidate at or above this
        similarity level is considered too similar.

    minimum_score:
        Optional minimum overall score.

    base_seed:
        Base for reproducible attempt seeds.

    keep_candidate_multiplier:
        Number of unique candidates retained internally relative
        to the requested output count.

    stop_when_enough_high_quality_patterns:
        End before maximum_attempts when enough candidates satisfy
        the early-stop score.

    early_stop_minimum_score:
        Minimum score required for early stopping.

    placement_seconds_per_attempt:
        Time limit passed to each placement engine.

    placement_nodes_per_attempt:
        Node limit passed to each placement engine.

    placement_backtracks_per_attempt:
        Backtracking limit passed to each placement engine.
    """

    patterns_to_keep: int = NUMBER_OF_PATTERNS

    maximum_attempts: Optional[int] = None

    attempts_per_requested_pattern: int = 15

    require_complete_layouts: bool = True

    validate_completed_layouts: bool = True

    reject_exact_duplicates: bool = True

    reject_similar_patterns: bool = True

    similarity_threshold: float = 0.92

    minimum_score: Optional[float] = None

    base_seed: Optional[int] = None

    keep_candidate_multiplier: int = 5

    stop_when_enough_high_quality_patterns: bool = True

    early_stop_minimum_score: float = 82.0

    placement_seconds_per_attempt: Optional[float] = 90.0

    placement_nodes_per_attempt: int = 500_000

    placement_backtracks_per_attempt: int = 250_000

    progress_interval: int = 5

    def __post_init__(self) -> None:
        if self.patterns_to_keep <= 0:
            raise ValueError(
                "patterns_to_keep must be greater than zero."
            )

        if (
            self.maximum_attempts is not None
            and self.maximum_attempts <= 0
        ):
            raise ValueError(
                "maximum_attempts must be positive or None."
            )

        if self.attempts_per_requested_pattern <= 0:
            raise ValueError(
                "attempts_per_requested_pattern must be positive."
            )

        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between 0 and 1."
            )

        if self.keep_candidate_multiplier <= 0:
            raise ValueError(
                "keep_candidate_multiplier must be positive."
            )

        if self.placement_nodes_per_attempt <= 0:
            raise ValueError(
                "placement_nodes_per_attempt must be positive."
            )

        if self.placement_backtracks_per_attempt <= 0:
            raise ValueError(
                "placement_backtracks_per_attempt must be positive."
            )

        if self.progress_interval <= 0:
            raise ValueError(
                "progress_interval must be positive."
            )

    @property
    def resolved_maximum_attempts(self) -> int:
        """Return the actual maximum attempt count."""
        if self.maximum_attempts is not None:
            return self.maximum_attempts

        return (
            self.patterns_to_keep
            * self.attempts_per_requested_pattern
        )

    @property
    def internal_candidate_limit(self) -> int:
        """Return the maximum candidate pool size."""
        return (
            self.patterns_to_keep
            * self.keep_candidate_multiplier
        )


# =========================================================
# Pattern optimizer
# =========================================================

class PatternOptimizer:
    """
    Generates, scores, deduplicates, and ranks patio patterns.

    Typical use:

        optimizer = PatternOptimizer(patio)

        result = optimizer.optimize()

        for pattern in result.patterns:
            print(pattern.rank, pattern.rating)
    """

    def __init__(
        self,
        patio: Patio,
        *,
        config: Optional[OptimizerConfig] = None,
        inventory: Optional[StoneInventory] = None,
        constraint_engine: Optional[
            ConstraintEngine
        ] = None,
        scorer: Optional[ScorerProtocol] = None,
        progress_callback: Optional[
            Callable[[int, int, int], None]
        ] = None,
    ) -> None:
        self.patio = patio

        self.config = config or OptimizerConfig()

        self.inventory_template = (
            inventory
            if inventory is not None
            else create_default_inventory()
        )

        self.constraint_engine = (
            constraint_engine
            if constraint_engine is not None
            else create_default_constraint_engine()
        )

        self.scorer = (
            scorer
            if scorer is not None
            else load_default_scorer()
        )

        self.progress_callback = progress_callback

        self._rng = random.Random(
            self.config.base_seed
        )

    # -----------------------------------------------------
    # Public optimization
    # -----------------------------------------------------

    def optimize(self) -> OptimizationResult:
        """Generate and retain the highest-rated patio patterns."""
        statistics_data = OptimizationStatistics(
            attempts_requested=(
                self.config.resolved_maximum_attempts
            )
        )

        accepted: List[OptimizedPattern] = []

        rejected: List[RejectedCandidate] = []

        exact_signatures: Set[str] = set()

        maximum_attempts = (
            self.config.resolved_maximum_attempts
        )

        for attempt_number in range(
            1,
            maximum_attempts + 1,
        ):
            attempt_start = time.perf_counter()

            seed = self._seed_for_attempt(
                attempt_number
            )

            placement_result = self._generate_candidate(
                attempt_number=attempt_number,
                seed=seed,
            )

            generation_seconds = (
                time.perf_counter()
                - attempt_start
            )

            statistics_data.attempts_completed += 1

            placement_stats = (
                placement_result.statistics
            )

            statistics_data.total_nodes_visited += (
                placement_stats.nodes_visited
            )

            statistics_data.total_backtracks += (
                placement_stats.backtracks
            )

            statistics_data.total_candidate_placements_tested += (
                placement_stats.placements_tested
            )

            if placement_result.completed:
                statistics_data.complete_layouts_generated += 1
            else:
                statistics_data.incomplete_layouts_generated += 1

            rejection_reason = self._basic_rejection_reason(
                placement_result
            )

            if rejection_reason is not None:
                rejected.append(
                    RejectedCandidate(
                        attempt_number=attempt_number,
                        seed=seed,
                        reason=rejection_reason,
                        completed=placement_result.completed,
                        coverage_ratio=(
                            placement_result.coverage_ratio
                        ),
                        generation_seconds=generation_seconds,
                    )
                )

                self._report_progress(
                    attempt_number,
                    maximum_attempts,
                    len(accepted),
                )

                continue

            placements = tuple(
                placement_result.layout.placements
            )

            if self.config.validate_completed_layouts:
                validation = (
                    self.constraint_engine
                    .validate_complete_layout(
                        placement_result.layout
                    )
                )

                if not validation.is_valid:
                    statistics_data.invalid_layouts_rejected += 1

                    rejected.append(
                        RejectedCandidate(
                            attempt_number=attempt_number,
                            seed=seed,
                            reason=(
                                "Final layout failed constraint "
                                "validation."
                            ),
                            completed=placement_result.completed,
                            coverage_ratio=(
                                placement_result.coverage_ratio
                            ),
                            generation_seconds=(
                                generation_seconds
                            ),
                        )
                    )

                    self._report_progress(
                        attempt_number,
                        maximum_attempts,
                        len(accepted),
                    )

                    continue

            exact_signature = create_exact_signature(
                placements
            )

            if (
                self.config.reject_exact_duplicates
                and exact_signature in exact_signatures
            ):
                statistics_data.exact_duplicates_rejected += 1

                rejected.append(
                    RejectedCandidate(
                        attempt_number=attempt_number,
                        seed=seed,
                        reason="Exact duplicate layout.",
                        completed=True,
                        coverage_ratio=1.0,
                        generation_seconds=generation_seconds,
                    )
                )

                self._report_progress(
                    attempt_number,
                    maximum_attempts,
                    len(accepted),
                )

                continue

            score = normalize_score_result(
                self.scorer.score_layout(
                    self.patio,
                    placements,
                )
            )

            if (
                self.config.minimum_score is not None
                and score.overall_score
                < self.config.minimum_score
            ):
                statistics_data.score_threshold_rejections += 1

                rejected.append(
                    RejectedCandidate(
                        attempt_number=attempt_number,
                        seed=seed,
                        reason=(
                            "Pattern score below configured "
                            "minimum."
                        ),
                        completed=True,
                        coverage_ratio=1.0,
                        generation_seconds=generation_seconds,
                    )
                )

                self._report_progress(
                    attempt_number,
                    maximum_attempts,
                    len(accepted),
                )

                continue

            structural_signature = (
                create_structural_signature(
                    placements,
                    self.patio,
                )
            )

            if self.config.reject_similar_patterns:
                similar_pattern = self._find_similar_pattern(
                    placements,
                    accepted,
                )

                if similar_pattern is not None:
                    statistics_data.similar_patterns_rejected += 1

                    # Keep the stronger of two similar layouts.
                    if (
                        score.overall_score
                        > similar_pattern.overall_score
                    ):
                        accepted.remove(similar_pattern)

                        exact_signatures.discard(
                            similar_pattern.exact_signature
                        )
                    else:
                        rejected.append(
                            RejectedCandidate(
                                attempt_number=attempt_number,
                                seed=seed,
                                reason=(
                                    "Pattern too similar to an "
                                    "existing higher-rated layout."
                                ),
                                completed=True,
                                coverage_ratio=1.0,
                                generation_seconds=(
                                    generation_seconds
                                ),
                            )
                        )

                        self._report_progress(
                            attempt_number,
                            maximum_attempts,
                            len(accepted),
                        )

                        continue

            pattern = OptimizedPattern(
                rank=0,
                pattern_id=create_pattern_id(
                    exact_signature,
                    seed,
                ),
                seed=seed,
                placements=placements,
                score=score,
                placement_result=placement_result,
                exact_signature=exact_signature,
                structural_signature=(
                    structural_signature
                ),
                generation_attempt=attempt_number,
                generation_seconds=generation_seconds,
            )

            accepted.append(pattern)

            exact_signatures.add(
                exact_signature
            )

            accepted.sort(
                key=pattern_sort_key,
                reverse=True,
            )

            internal_limit = (
                self.config.internal_candidate_limit
            )

            if len(accepted) > internal_limit:
                removed = accepted[
                    internal_limit:
                ]

                accepted = accepted[
                    :internal_limit
                ]

                for removed_pattern in removed:
                    exact_signatures.discard(
                        removed_pattern.exact_signature
                    )

            statistics_data.accepted_unique_patterns = (
                len(accepted)
            )

            self._report_progress(
                attempt_number,
                maximum_attempts,
                len(accepted),
            )

            if self._should_stop_early(
                accepted
            ):
                break

        statistics_data.finish()

        ranked = rank_patterns(
            accepted[
                :self.config.patterns_to_keep
            ]
        )

        statistics_data.accepted_unique_patterns = len(
            ranked
        )

        return OptimizationResult(
            patio=self.patio,
            patterns=ranked,
            rejected=tuple(rejected),
            statistics=statistics_data,
            requested_pattern_count=(
                self.config.patterns_to_keep
            ),
        )

    # -----------------------------------------------------
    # Candidate generation
    # -----------------------------------------------------

    def _generate_candidate(
        self,
        *,
        attempt_number: int,
        seed: Optional[int],
    ) -> PlacementResult:
        """Run one independent placement attempt."""
        spiral_config = alternate_spiral_config(
            attempt_number,
            base_seed=self.config.base_seed,
        )

        spiral = SpiralGenerator(
            patio=self.patio,
            config=spiral_config,
        )

        placement_config = PlacementConfig(
            random_seed=seed,
            maximum_nodes=(
                self.config
                .placement_nodes_per_attempt
            ),
            maximum_seconds=(
                self.config
                .placement_seconds_per_attempt
            ),
            maximum_backtracks=(
                self.config
                .placement_backtracks_per_attempt
            ),
            prefer_large_stones=True,
            large_stone_center_weight=(
                1.7
                + 0.15
                * ((attempt_number - 1) % 5)
            ),
            stone_size_randomness=(
                0.10
                + 0.02
                * ((attempt_number - 1) % 6)
            ),
            orientation_randomness=(
                0.05
                + 0.02
                * ((attempt_number - 1) % 5)
            ),
            anchor_randomness=(
                0.05
                + 0.015
                * ((attempt_number - 1) % 6)
            ),
            maximum_candidates_per_step=80,
            retain_best_partial=True,
            stop_at_first_complete=True,
            prefer_edge_contact=True,
            prefer_fewer_new_frontier_edges=True,
            use_constraint_warnings_in_ordering=True,
        )

        engine = PatioPlacementEngine(
            patio=self.patio,
            inventory=self.inventory_template.clone(),
            constraint_engine=self.constraint_engine,
            spiral=spiral,
            config=placement_config,
        )

        return engine.generate()

    # -----------------------------------------------------
    # Rejection and similarity
    # -----------------------------------------------------

    def _basic_rejection_reason(
        self,
        result: PlacementResult,
    ) -> Optional[str]:
        """Return an early rejection reason, if any."""
        if (
            self.config.require_complete_layouts
            and not result.completed
        ):
            return (
                "Placement search did not complete the patio."
            )

        expected_area = (
            self.patio.width_grid
            * self.patio.height_grid
        )

        actual_area = total_covered_area_grid(
            result.layout.placements
        )

        if result.completed and actual_area != expected_area:
            return (
                "Placement result was marked complete but did "
                "not cover the exact patio area."
            )

        return None

    def _find_similar_pattern(
        self,
        placements: Sequence[StonePlacement],
        accepted: Sequence[OptimizedPattern],
    ) -> Optional[OptimizedPattern]:
        """Return an accepted pattern that is too similar."""
        for existing in accepted:
            similarity = layout_similarity(
                placements,
                existing.placements,
                self.patio,
            )

            if (
                similarity
                >= self.config.similarity_threshold
            ):
                return existing

        return None

    # -----------------------------------------------------
    # Seeds and stopping
    # -----------------------------------------------------

    def _seed_for_attempt(
        self,
        attempt_number: int,
    ) -> Optional[int]:
        """Return one reproducible or random attempt seed."""
        if self.config.base_seed is not None:
            return (
                self.config.base_seed
                + attempt_number * 104_729
            )

        return self._rng.randrange(
            1,
            2_147_483_647,
        )

    def _should_stop_early(
        self,
        accepted: Sequence[OptimizedPattern],
    ) -> bool:
        """Determine whether enough strong patterns exist."""
        if (
            not self.config
            .stop_when_enough_high_quality_patterns
        ):
            return False

        if (
            len(accepted)
            < self.config.patterns_to_keep
        ):
            return False

        top_patterns = sorted(
            accepted,
            key=pattern_sort_key,
            reverse=True,
        )[:self.config.patterns_to_keep]

        return all(
            pattern.overall_score
            >= self.config.early_stop_minimum_score
            for pattern in top_patterns
        )

    def _report_progress(
        self,
        attempt_number: int,
        maximum_attempts: int,
        accepted_count: int,
    ) -> None:
        """Report periodic optimizer progress."""
        should_report = (
            attempt_number == 1
            or attempt_number == maximum_attempts
            or attempt_number
            % self.config.progress_interval
            == 0
        )

        if not should_report:
            return

        if self.progress_callback is not None:
            self.progress_callback(
                attempt_number,
                maximum_attempts,
                accepted_count,
            )


# =========================================================
# Temporary fallback scorer
# =========================================================

class FallbackPatioScorer:
    """
    Temporary scorer used until scoring.py is implemented.

    This scorer evaluates the requested artistic qualities:

        - large stones near the center;
        - flowing outward movement;
        - staggered joints;
        - repeated-pattern avoidance;
        - natural transitions;
        - visual weight balance;
        - border quality.

    scoring.py should later replace and expand this logic.
    """

    def score_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> OptimizerScore:
        if not placements:
            return OptimizerScore(
                overall_score=0.0,
                rating=0.0,
                component_scores={},
                notes=("Empty layout.",),
            )

        components = {
            "center_weight": score_center_weight(
                patio,
                placements,
            ),
            "outward_flow": score_outward_flow(
                patio,
                placements,
            ),
            "staggered_joints": score_staggered_joints(
                patio,
                placements,
            ),
            "pattern_variety": score_pattern_variety(
                placements,
            ),
            "natural_transitions": score_natural_transitions(
                placements,
            ),
            "visual_weight_balance": score_visual_balance(
                patio,
                placements,
            ),
            "border_quality": score_border_quality(
                patio,
                placements,
            ),
        }

        weights = {
            "center_weight": 0.18,
            "outward_flow": 0.15,
            "staggered_joints": 0.18,
            "pattern_variety": 0.13,
            "natural_transitions": 0.13,
            "visual_weight_balance": 0.12,
            "border_quality": 0.11,
        }

        overall = sum(
            components[name] * weights[name]
            for name in weights
        )

        four_corner_count = len(
            four_stone_meeting_points(
                placements,
                patio=patio,
            )
        )

        same_type_contacts = len(
            same_type_edge_adjacent_pairs(
                placements
            )
        )

        penalties = {
            "four_corner_meetings": float(
                four_corner_count
            ),
            "same_type_contacts": float(
                same_type_contacts
            ),
            "longest_seam_grid": float(
                longest_continuous_seam_grid(
                    placements
                )
            ),
        }

        overall -= four_corner_count * 8.0
        overall -= same_type_contacts * 3.0

        overall = clamp(overall, 0.0, 100.0)

        return OptimizerScore(
            overall_score=overall,
            rating=overall / 10.0,
            component_scores=components,
            penalties=penalties,
        )


# =========================================================
# Fallback scoring functions
# =========================================================

def score_center_weight(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> float:
    """Reward larger stones near the patio center."""
    patio_center = (
        patio.width_grid / 2.0,
        patio.height_grid / 2.0,
    )

    maximum_distance = max(
        math.hypot(
            patio_center[0],
            patio_center[1],
        ),
        1.0,
    )

    weighted_quality = 0.0
    total_area = 0.0

    for placement in placements:
        area = placement.rectangle.area_grid

        center_x, center_y = placement.center

        distance = math.hypot(
            center_x - patio_center[0],
            center_y - patio_center[1],
        )

        center_factor = clamp(
            1.0 - distance / maximum_distance,
            0.0,
            1.0,
        )

        weighted_quality += (
            area
            * center_factor
            * area
        )

        total_area += area * area

    if total_area == 0:
        return 0.0

    return clamp(
        weighted_quality / total_area * 100.0,
        0.0,
        100.0,
    )


def score_outward_flow(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> float:
    """
    Reward long stone orientations that approximately follow the
    radial direction away from the patio center.
    """
    patio_center = (
        patio.width_grid / 2.0,
        patio.height_grid / 2.0,
    )

    total_weight = 0.0
    aligned_weight = 0.0

    for placement in placements:
        rectangle = placement.rectangle

        dx = abs(
            rectangle.center[0]
            - patio_center[0]
        )

        dy = abs(
            rectangle.center[1]
            - patio_center[1]
        )

        radial_horizontal = dx >= dy

        stone_horizontal = (
            rectangle.width >= rectangle.height
        )

        area = rectangle.area_grid

        total_weight += area

        if radial_horizontal == stone_horizontal:
            aligned_weight += area
        elif rectangle.width == rectangle.height:
            aligned_weight += area * 0.75
        else:
            aligned_weight += area * 0.30

    if total_weight == 0:
        return 0.0

    return clamp(
        aligned_weight / total_weight * 100.0,
        0.0,
        100.0,
    )


def score_staggered_joints(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> float:
    """Reward short, interrupted seams and penalize long runs."""
    seams = shared_seam_segments(
        placements
    )

    if not seams:
        return 50.0

    longest = longest_continuous_seam_grid(
        placements
    )

    patio_span = max(
        patio.width_grid,
        patio.height_grid,
        1,
    )

    longest_ratio = longest / patio_span

    seam_lengths = [
        seam.length_grid
        for seam in seams
    ]

    average_length = statistics.mean(
        seam_lengths
    )

    average_ratio = (
        average_length / patio_span
    )

    score = (
        100.0
        - longest_ratio * 65.0
        - average_ratio * 35.0
    )

    return clamp(score, 0.0, 100.0)


def score_pattern_variety(
    placements: Sequence[StonePlacement],
) -> float:
    """Reward varied stone-size and orientation distribution."""
    if not placements:
        return 0.0

    stone_counts: Dict[str, int] = {}

    orientation_counts: Dict[
        Tuple[str, bool],
        int
    ] = {}

    for placement in placements:
        stone_counts[placement.stone_name] = (
            stone_counts.get(
                placement.stone_name,
                0,
            )
            + 1
        )

        key = (
            placement.stone_name,
            placement.rotated,
        )

        orientation_counts[key] = (
            orientation_counts.get(
                key,
                0,
            )
            + 1
        )

    type_diversity = min(
        len(stone_counts) / 12.0,
        1.0,
    )

    maximum_repeat = max(
        stone_counts.values()
    ) / len(placements)

    repeat_quality = clamp(
        1.0 - maximum_repeat,
        0.0,
        1.0,
    )

    orientation_diversity = min(
        len(orientation_counts)
        / max(len(stone_counts) * 1.5, 1.0),
        1.0,
    )

    return clamp(
        (
            type_diversity * 0.45
            + repeat_quality * 0.35
            + orientation_diversity * 0.20
        )
        * 100.0,
        0.0,
        100.0,
    )


def score_natural_transitions(
    placements: Sequence[StonePlacement],
) -> float:
    """
    Reward adjacency between stones with reasonably related areas,
    avoiding abrupt jumps between very small and very large stones.
    """
    pairs = edge_adjacent_pairs(
        placements
    )

    if not pairs:
        return 50.0

    qualities = []

    for first, second, shared_length in pairs:
        area_a = first.rectangle.area_grid
        area_b = second.rectangle.area_grid

        ratio = (
            min(area_a, area_b)
            / max(area_a, area_b)
        )

        contact_weight = max(
            shared_length,
            1,
        )

        qualities.extend(
            [ratio] * contact_weight
        )

    return clamp(
        statistics.mean(qualities) * 100.0,
        0.0,
        100.0,
    )


def score_visual_balance(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> float:
    """Reward an area-weighted center close to the patio center."""
    offset = visual_balance_offset(
        placements,
        patio,
    )

    maximum_offset = max(
        math.hypot(
            patio.width_grid / 2.0,
            patio.height_grid / 2.0,
        ),
        1.0,
    )

    return clamp(
        (
            1.0
            - offset / maximum_offset
        )
        * 100.0,
        0.0,
        100.0,
    )


def score_border_quality(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> float:
    """
    Reward borders made from moderate or large stones and avoid
    excessive tiny-stone concentration along the perimeter.
    """
    border_stones = []

    for placement in placements:
        contact = border_contact_length_grid(
            placement.rectangle,
            patio,
        )

        if contact > 0:
            border_stones.append(
                (
                    placement,
                    contact,
                )
            )

    if not border_stones:
        return 0.0

    total_contact = sum(
        contact
        for _, contact in border_stones
    )

    weighted_area = sum(
        placement.rectangle.area_grid
        * contact
        for placement, contact in border_stones
    )

    average_border_area = (
        weighted_area / total_contact
    )

    largest_possible_area = max(
        placement.rectangle.area_grid
        for placement in placements
    )

    size_quality = clamp(
        average_border_area
        / max(largest_possible_area, 1),
        0.0,
        1.0,
    )

    border_type_counts: Dict[str, int] = {}

    for placement, _ in border_stones:
        border_type_counts[
            placement.stone_name
        ] = (
            border_type_counts.get(
                placement.stone_name,
                0,
            )
            + 1
        )

    repetition = (
        max(border_type_counts.values())
        / len(border_stones)
    )

    variety_quality = clamp(
        1.0 - repetition,
        0.0,
        1.0,
    )

    return clamp(
        (
            size_quality * 0.55
            + variety_quality * 0.45
        )
        * 100.0,
        0.0,
        100.0,
    )


# =========================================================
# Deduplication and similarity
# =========================================================

def create_exact_signature(
    placements: Sequence[StonePlacement],
) -> str:
    """
    Create an exact placement signature.

    Placement IDs are ignored because they may vary between
    generation attempts.
    """
    records = sorted(
        (
            placement.stone_name,
            placement.x,
            placement.y,
            placement.width_grid,
            placement.height_grid,
            int(placement.rotated),
        )
        for placement in placements
    )

    raw = "|".join(
        ",".join(map(str, record))
        for record in records
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def create_structural_signature(
    placements: Sequence[StonePlacement],
    patio: Patio,
) -> str:
    """
    Create a coarser signature based on the stone type occupying
    each grid cell.

    The signature helps compare layouts whose placement IDs differ.
    """
    cell_values = [
        ""
        for _ in range(
            patio.width_grid
            * patio.height_grid
        )
    ]

    for placement in placements:
        for cell in placement.rectangle.occupied_cells():
            index = (
                cell.y * patio.width_grid
                + cell.x
            )

            cell_values[index] = (
                placement.stone_name
            )

    raw = "|".join(
        cell_values
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def layout_similarity(
    first: Sequence[StonePlacement],
    second: Sequence[StonePlacement],
    patio: Patio,
) -> float:
    """
    Return layout similarity from 0.0 through 1.0.

    Similarity combines:
        - equal stone type at corresponding grid cells;
        - equal boundary locations;
        - comparable stone-size frequency.
    """
    first_cells = cell_type_map(
        first
    )

    second_cells = cell_type_map(
        second
    )

    total_cells = (
        patio.width_grid
        * patio.height_grid
    )

    matching_cells = 0

    for y in range(patio.height_grid):
        for x in range(patio.width_grid):
            point = GridPoint(x, y)

            if (
                first_cells.get(point)
                == second_cells.get(point)
            ):
                matching_cells += 1

    cell_similarity = (
        matching_cells / total_cells
        if total_cells
        else 0.0
    )

    first_boundaries = unit_boundary_signature(
        first
    )

    second_boundaries = unit_boundary_signature(
        second
    )

    boundary_union = (
        first_boundaries
        | second_boundaries
    )

    boundary_similarity = (
        len(
            first_boundaries
            & second_boundaries
        )
        / len(boundary_union)
        if boundary_union
        else 1.0
    )

    frequency_similarity = stone_frequency_similarity(
        first,
        second,
    )

    return clamp(
        (
            cell_similarity * 0.45
            + boundary_similarity * 0.40
            + frequency_similarity * 0.15
        ),
        0.0,
        1.0,
    )


def cell_type_map(
    placements: Sequence[StonePlacement],
) -> Dict[GridPoint, str]:
    """Map each occupied cell to its canonical stone type."""
    result: Dict[GridPoint, str] = {}

    for placement in placements:
        for cell in placement.rectangle.occupied_cells():
            result[cell] = placement.stone_name

    return result


def unit_boundary_signature(
    placements: Sequence[StonePlacement],
) -> Set[
    Tuple[int, int, int, int]
]:
    """Return all unit stone-boundary segments."""
    boundaries: Set[
        Tuple[int, int, int, int]
    ] = set()

    for placement in placements:
        for edge in (
            placement.rectangle
            .boundary_unit_segments()
        ):
            boundaries.add(
                (
                    edge.start.x,
                    edge.start.y,
                    edge.end.x,
                    edge.end.y,
                )
            )

    return boundaries


def stone_frequency_similarity(
    first: Sequence[StonePlacement],
    second: Sequence[StonePlacement],
) -> float:
    """Compare stone-type frequency distributions."""
    first_counts = count_stone_types(
        first
    )

    second_counts = count_stone_types(
        second
    )

    names = (
        set(first_counts)
        | set(second_counts)
    )

    if not names:
        return 1.0

    first_total = max(
        len(first),
        1,
    )

    second_total = max(
        len(second),
        1,
    )

    difference = sum(
        abs(
            first_counts.get(name, 0)
            / first_total
            - second_counts.get(name, 0)
            / second_total
        )
        for name in names
    )

    return clamp(
        1.0 - difference / 2.0,
        0.0,
        1.0,
    )


def count_stone_types(
    placements: Sequence[StonePlacement],
) -> Dict[str, int]:
    """Return placement counts by canonical stone type."""
    counts: Dict[str, int] = {}

    for placement in placements:
        counts[
            placement.stone_name
        ] = (
            counts.get(
                placement.stone_name,
                0,
            )
            + 1
        )

    return counts


# =========================================================
# Score normalization
# =========================================================

def load_default_scorer() -> ScorerProtocol:
    """
    Load scoring.PatioScorer when available.

    Otherwise return the temporary fallback scorer.
    """
    try:
        from scoring import PatioScorer  # type: ignore

        return PatioScorer()

    except (
        ImportError,
        AttributeError,
    ):
        return FallbackPatioScorer()


def normalize_score_result(
    raw_score: object,
) -> OptimizerScore:
    """
    Convert scoring.py output to OptimizerScore.

    This allows scoring.py to return its own dataclass as long as
    it exposes compatible attributes.
    """
    if isinstance(
        raw_score,
        OptimizerScore,
    ):
        return raw_score

    overall = getattr(
        raw_score,
        "overall_score",
        None,
    )

    if overall is None:
        raise OptimizationError(
            "The scorer result must provide overall_score."
        )

    rating = getattr(
        raw_score,
        "rating",
        float(overall) / 10.0,
    )

    components = getattr(
        raw_score,
        "component_scores",
        {},
    )

    penalties = getattr(
        raw_score,
        "penalties",
        {},
    )

    notes = getattr(
        raw_score,
        "notes",
        (),
    )

    return OptimizerScore(
        overall_score=float(overall),
        rating=float(rating),
        component_scores=dict(components),
        penalties=dict(penalties),
        notes=tuple(notes),
    )


# =========================================================
# Ranking helpers
# =========================================================

def pattern_sort_key(
    pattern: OptimizedPattern,
) -> Tuple[float, float, int]:
    """Return deterministic descending ranking key."""
    return (
        pattern.overall_score,
        pattern.rating,
        -pattern.stone_count,
    )


def rank_patterns(
    patterns: Sequence[OptimizedPattern],
) -> Tuple[OptimizedPattern, ...]:
    """Sort patterns and assign ranks starting at one."""
    ordered = sorted(
        patterns,
        key=pattern_sort_key,
        reverse=True,
    )

    ranked = []

    for rank, pattern in enumerate(
        ordered,
        start=1,
    ):
        ranked.append(
            OptimizedPattern(
                rank=rank,
                pattern_id=pattern.pattern_id,
                seed=pattern.seed,
                placements=pattern.placements,
                score=pattern.score,
                placement_result=(
                    pattern.placement_result
                ),
                exact_signature=(
                    pattern.exact_signature
                ),
                structural_signature=(
                    pattern.structural_signature
                ),
                generation_attempt=(
                    pattern.generation_attempt
                ),
                generation_seconds=(
                    pattern.generation_seconds
                ),
            )
        )

    return tuple(ranked)


def create_pattern_id(
    exact_signature: str,
    seed: Optional[int],
) -> str:
    """Create a short, stable pattern identifier."""
    seed_text = (
        "none"
        if seed is None
        else str(seed)
    )

    raw = (
        exact_signature
        + ":"
        + seed_text
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:12]


def clamp(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """Clamp a value to an inclusive range."""
    return max(
        minimum,
        min(maximum, value),
    )


# =========================================================
# Convenience factory
# =========================================================

def create_default_optimizer(
    patio: Patio,
    *,
    base_seed: Optional[int] = None,
    progress_callback: Optional[
        Callable[[int, int, int], None]
    ] = None,
) -> PatternOptimizer:
    """
    Create the recommended optimizer for twenty patterns.

    By default, it permits up to 300 placement attempts:
        20 requested patterns x 15 attempts each.
    """
    return PatternOptimizer(
        patio=patio,
        config=OptimizerConfig(
            patterns_to_keep=20,
            maximum_attempts=None,
            attempts_per_requested_pattern=15,
            require_complete_layouts=True,
            validate_completed_layouts=True,
            reject_exact_duplicates=True,
            reject_similar_patterns=True,
            similarity_threshold=0.92,
            minimum_score=None,
            base_seed=base_seed,
            keep_candidate_multiplier=5,
            stop_when_enough_high_quality_patterns=True,
            early_stop_minimum_score=82.0,
            placement_seconds_per_attempt=90.0,
            placement_nodes_per_attempt=500_000,
            placement_backtracks_per_attempt=250_000,
            progress_interval=5,
        ),
        inventory=create_default_inventory(),
        constraint_engine=(
            create_default_constraint_engine()
        ),
        scorer=load_default_scorer(),
        progress_callback=progress_callback,
    )


# =========================================================
# Console progress helper
# =========================================================

def console_progress(
    attempt_number: int,
    maximum_attempts: int,
    accepted_count: int,
) -> None:
    """Print simple optimization progress."""
    print(
        f"Attempt {attempt_number:4d}/"
        f"{maximum_attempts:4d} | "
        f"unique accepted patterns: "
        f"{accepted_count:3d}"
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    test_patio = Patio(
        width_ft=6.0,
        height_ft=5.0,
    )

    test_optimizer = PatternOptimizer(
        patio=test_patio,
        config=OptimizerConfig(
            patterns_to_keep=3,
            maximum_attempts=12,
            require_complete_layouts=True,
            validate_completed_layouts=True,
            reject_exact_duplicates=True,
            reject_similar_patterns=True,
            similarity_threshold=0.94,
            base_seed=123_000,
            keep_candidate_multiplier=3,
            stop_when_enough_high_quality_patterns=False,
            placement_seconds_per_attempt=15.0,
            placement_nodes_per_attempt=100_000,
            placement_backtracks_per_attempt=50_000,
            progress_interval=1,
        ),
        progress_callback=console_progress,
    )

    result = test_optimizer.optimize()

    print("\nOptimization complete")
    print("-" * 60)

    print(
        "Requested patterns:",
        result.requested_pattern_count,
    )

    print(
        "Patterns retained:",
        result.pattern_count,
    )

    print(
        "Completed request:",
        result.completed_request,
    )

    print(
        "Attempts completed:",
        result.statistics.attempts_completed,
    )

    print(
        "Complete layouts generated:",
        result.statistics.complete_layouts_generated,
    )

    print(
        "Incomplete layouts:",
        result.statistics.incomplete_layouts_generated,
    )

    print(
        "Exact duplicates rejected:",
        result.statistics.exact_duplicates_rejected,
    )

    print(
        "Similar patterns rejected:",
        result.statistics.similar_patterns_rejected,
    )

    print(
        "Elapsed seconds:",
        f"{result.statistics.elapsed_seconds:.2f}",
    )

    if result.average_score is not None:
        print(
            "Average retained score:",
            f"{result.average_score:.2f}",
        )

    print("\nRanked patterns")
    print("-" * 60)

    for pattern in result.patterns:
        print(
            f"Rank {pattern.rank:2d} | "
            f"ID {pattern.pattern_id} | "
            f"Score {pattern.overall_score:6.2f} | "
            f"Rating {pattern.rating:4.1f}/10 | "
            f"Stones {pattern.stone_count:3d} | "
            f"Seed {pattern.seed}"
        )

        for name, value in (
            pattern.score.component_scores.items()
        ):
            print(
                f"    {name:24s}: "
                f"{value:6.2f}"
            )
