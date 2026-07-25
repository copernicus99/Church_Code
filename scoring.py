"""
=========================================================
scoring.py

Project:
    Artistic Patio Generator

Purpose:
    Rate completed patio layouts for artistic quality.

Responsibilities:
    - Score large-stone concentration near the center.
    - Score visual outward flow.
    - Score staggered joints.
    - Score stone-size and orientation variety.
    - Score natural transitions between neighboring stones.
    - Score visual weight balance.
    - Score border quality.
    - Penalize repeated local arrangements.
    - Penalize long continuous seams.
    - Penalize same-size edge adjacency.
    - Penalize four-stone corner meetings.
    - Penalize excessive clustering of small stones.
    - Produce a normalized 0-to-100 overall score.
    - Produce a human-readable 0-to-10 rating.

This module does not generate or alter layouts.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import statistics
from typing import (
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from geometry import (
    Edge,
    GridPoint,
    Orientation,
    StonePlacement,
    border_contact_length_grid,
    edge_adjacent_pairs,
    four_stone_meeting_points,
    layout_center_of_area,
    longest_continuous_seam_grid,
    merge_collinear_edges,
    same_type_edge_adjacent_pairs,
    shared_seam_segments,
    total_covered_area_grid,
    visual_balance_offset,
)
from settings import Patio


# =========================================================
# Score category names
# =========================================================

CENTER_WEIGHT = "center_weight"
OUTWARD_FLOW = "outward_flow"
STAGGERED_JOINTS = "staggered_joints"
PATTERN_VARIETY = "pattern_variety"
NATURAL_TRANSITIONS = "natural_transitions"
VISUAL_WEIGHT_BALANCE = "visual_weight_balance"
BORDER_QUALITY = "border_quality"
ORIENTATION_VARIETY = "orientation_variety"
SMALL_STONE_DISTRIBUTION = "small_stone_distribution"


# =========================================================
# Exceptions
# =========================================================

class ScoringError(Exception):
    """Base exception for patio-scoring errors."""


class InvalidScoringWeightsError(ScoringError):
    """Raised when scoring weights are invalid."""


# =========================================================
# Scoring configuration
# =========================================================

@dataclass(frozen=True)
class ScoringWeights:
    """
    Relative importance of each artistic scoring category.

    The values need not total 1.0. They are normalized
    automatically when the overall score is calculated.
    """

    center_weight: float = 18.0

    outward_flow: float = 14.0

    staggered_joints: float = 17.0

    pattern_variety: float = 11.0

    natural_transitions: float = 11.0

    visual_weight_balance: float = 12.0

    border_quality: float = 10.0

    orientation_variety: float = 4.0

    small_stone_distribution: float = 3.0

    def __post_init__(self) -> None:
        values = self.as_dict()

        for name, value in values.items():
            if not math.isfinite(value):
                raise InvalidScoringWeightsError(
                    f"Weight {name} must be finite."
                )

            if value < 0:
                raise InvalidScoringWeightsError(
                    f"Weight {name} cannot be negative."
                )

        if sum(values.values()) <= 0:
            raise InvalidScoringWeightsError(
                "At least one scoring weight must be positive."
            )

    def as_dict(self) -> Dict[str, float]:
        """Return weights keyed by scoring category."""
        return {
            CENTER_WEIGHT: self.center_weight,
            OUTWARD_FLOW: self.outward_flow,
            STAGGERED_JOINTS: self.staggered_joints,
            PATTERN_VARIETY: self.pattern_variety,
            NATURAL_TRANSITIONS: self.natural_transitions,
            VISUAL_WEIGHT_BALANCE: self.visual_weight_balance,
            BORDER_QUALITY: self.border_quality,
            ORIENTATION_VARIETY: self.orientation_variety,
            SMALL_STONE_DISTRIBUTION: (
                self.small_stone_distribution
            ),
        }


@dataclass(frozen=True)
class PenaltyConfig:
    """
    Deductions applied after weighted artistic scoring.

    Penalties are measured in final overall-score points.
    """

    four_stone_meeting_penalty: float = 12.0

    same_type_edge_contact_penalty: float = 4.0

    long_seam_penalty_per_grid_unit: float = 0.75

    long_seam_free_allowance_grid: int = 8

    repeated_local_pattern_penalty: float = 1.5

    excessive_small_stone_cluster_penalty: float = 2.5

    incomplete_coverage_penalty_per_percent: float = 2.0

    isolated_stone_penalty: float = 3.0

    border_monotony_penalty: float = 3.0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if isinstance(value, (int, float)) and value < 0:
                raise ValueError(
                    f"{name} cannot be negative."
                )


@dataclass(frozen=True)
class ScoringConfig:
    """Complete artistic-scoring configuration."""

    weights: ScoringWeights = field(
        default_factory=ScoringWeights
    )

    penalties: PenaltyConfig = field(
        default_factory=PenaltyConfig
    )

    center_reference_percentile: float = 0.35

    small_stone_area_threshold_grid: int = 8

    large_stone_area_threshold_grid: int = 18

    natural_transition_best_ratio: float = 0.60

    local_pattern_window_grid: int = 6

    small_cluster_radius_grid: float = 5.0

    ideal_border_average_area_ratio: float = 0.55

    ideal_orientation_balance: float = 0.50

    include_coverage_in_score: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.center_reference_percentile <= 1.0:
            raise ValueError(
                "center_reference_percentile must be "
                "greater than 0 and at most 1."
            )

        if self.small_stone_area_threshold_grid <= 0:
            raise ValueError(
                "small_stone_area_threshold_grid must be positive."
            )

        if self.large_stone_area_threshold_grid <= 0:
            raise ValueError(
                "large_stone_area_threshold_grid must be positive."
            )

        if not 0.0 < self.natural_transition_best_ratio <= 1.0:
            raise ValueError(
                "natural_transition_best_ratio must be "
                "greater than 0 and at most 1."
            )

        if self.local_pattern_window_grid <= 0:
            raise ValueError(
                "local_pattern_window_grid must be positive."
            )

        if self.small_cluster_radius_grid <= 0:
            raise ValueError(
                "small_cluster_radius_grid must be positive."
            )

        if not 0.0 <= self.ideal_border_average_area_ratio <= 1.0:
            raise ValueError(
                "ideal_border_average_area_ratio must be "
                "between 0 and 1."
            )

        if not 0.0 <= self.ideal_orientation_balance <= 1.0:
            raise ValueError(
                "ideal_orientation_balance must be "
                "between 0 and 1."
            )


# =========================================================
# Score result
# =========================================================

@dataclass(frozen=True)
class LayoutScore:
    """
    Complete artistic score for one patio layout.

    This output is directly compatible with optimizer.py.
    """

    overall_score: float

    rating: float

    grade: str

    component_scores: Mapping[str, float]

    penalties: Mapping[str, float]

    weighted_component_total: float

    total_penalty: float

    notes: Tuple[str, ...] = ()

    measurements: Mapping[str, float] = field(
        default_factory=dict
    )

    @property
    def stars(self) -> float:
        """Return a zero-to-five-star representation."""
        return self.rating / 2.0

    @property
    def percentage(self) -> float:
        """Return overall score as a percentage."""
        return self.overall_score

    def component(
        self,
        name: str,
    ) -> Optional[float]:
        """Return one named component score."""
        return self.component_scores.get(name)


# =========================================================
# Patio scorer
# =========================================================

class PatioScorer:
    """
    Calculate artistic quality scores for patio layouts.

    Typical use:

        scorer = PatioScorer()

        result = scorer.score_layout(
            patio,
            placements,
        )

        print(result.rating)
    """

    def __init__(
        self,
        config: Optional[ScoringConfig] = None,
    ) -> None:
        self.config = config or ScoringConfig()

    def score_layout(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> LayoutScore:
        """Rate one patio layout."""
        placement_list = tuple(placements)

        if not placement_list:
            return LayoutScore(
                overall_score=0.0,
                rating=0.0,
                grade="Unusable",
                component_scores={
                    name: 0.0
                    for name in self.config.weights.as_dict()
                },
                penalties={
                    "empty_layout": 100.0,
                },
                weighted_component_total=0.0,
                total_penalty=100.0,
                notes=("The layout contains no stones.",),
                measurements={},
            )

        components = {
            CENTER_WEIGHT: self.score_center_weight(
                patio,
                placement_list,
            ),
            OUTWARD_FLOW: self.score_outward_flow(
                patio,
                placement_list,
            ),
            STAGGERED_JOINTS: self.score_staggered_joints(
                patio,
                placement_list,
            ),
            PATTERN_VARIETY: self.score_pattern_variety(
                placement_list,
            ),
            NATURAL_TRANSITIONS: (
                self.score_natural_transitions(
                    placement_list
                )
            ),
            VISUAL_WEIGHT_BALANCE: (
                self.score_visual_weight_balance(
                    patio,
                    placement_list,
                )
            ),
            BORDER_QUALITY: self.score_border_quality(
                patio,
                placement_list,
            ),
            ORIENTATION_VARIETY: (
                self.score_orientation_variety(
                    placement_list
                )
            ),
            SMALL_STONE_DISTRIBUTION: (
                self.score_small_stone_distribution(
                    patio,
                    placement_list,
                )
            ),
        }

        weighted_total = self._weighted_average(
            components
        )

        penalty_values, measurements = (
            self.calculate_penalties(
                patio,
                placement_list,
            )
        )

        total_penalty = sum(
            penalty_values.values()
        )

        overall = clamp(
            weighted_total - total_penalty,
            0.0,
            100.0,
        )

        notes = self._create_notes(
            components=components,
            penalties=penalty_values,
            measurements=measurements,
            overall_score=overall,
        )

        return LayoutScore(
            overall_score=round(overall, 3),
            rating=round(overall / 10.0, 2),
            grade=score_grade(overall),
            component_scores={
                name: round(value, 3)
                for name, value in components.items()
            },
            penalties={
                name: round(value, 3)
                for name, value in penalty_values.items()
            },
            weighted_component_total=round(
                weighted_total,
                3,
            ),
            total_penalty=round(
                total_penalty,
                3,
            ),
            notes=notes,
            measurements={
                name: round(value, 4)
                for name, value in measurements.items()
            },
        )

    # =====================================================
    # Component scores
    # =====================================================

    def score_center_weight(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward large stones positioned toward the patio center.

        Larger stones receive more influence than smaller stones.
        A layout with large stones near the edge scores lower.
        """
        patio_center_x = patio.width_grid / 2.0
        patio_center_y = patio.height_grid / 2.0

        maximum_distance = max(
            math.hypot(
                patio_center_x,
                patio_center_y,
            ),
            1.0,
        )

        maximum_area = max(
            placement.rectangle.area_grid
            for placement in placements
        )

        weighted_quality = 0.0
        total_weight = 0.0

        for placement in placements:
            rectangle = placement.rectangle
            center_x, center_y = rectangle.center

            distance = math.hypot(
                center_x - patio_center_x,
                center_y - patio_center_y,
            )

            normalized_distance = clamp(
                distance / maximum_distance,
                0.0,
                1.0,
            )

            center_quality = (
                1.0 - normalized_distance
            )

            normalized_area = (
                rectangle.area_grid
                / maximum_area
            )

            stone_weight = (
                rectangle.area_grid
                * (
                    0.30
                    + 0.70 * normalized_area
                )
            )

            weighted_quality += (
                center_quality * stone_weight
            )

            total_weight += stone_weight

        if total_weight <= 0:
            return 0.0

        base_score = (
            weighted_quality
            / total_weight
            * 100.0
        )

        central_large_bonus = (
            self._central_large_stone_bonus(
                patio,
                placements,
            )
        )

        return clamp(
            base_score * 0.85
            + central_large_bonus * 0.15,
            0.0,
            100.0,
        )

    def score_outward_flow(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward stone orientations and adjacency paths that appear
        to move outward from the patio center.
        """
        patio_center = (
            patio.width_grid / 2.0,
            patio.height_grid / 2.0,
        )

        orientation_quality = 0.0
        orientation_weight = 0.0

        for placement in placements:
            rectangle = placement.rectangle
            center_x, center_y = rectangle.center

            dx = center_x - patio_center[0]
            dy = center_y - patio_center[1]

            radial_angle = math.atan2(
                dy,
                dx,
            )

            if rectangle.width == rectangle.height:
                alignment = 0.75

            else:
                stone_angle = (
                    0.0
                    if rectangle.width > rectangle.height
                    else math.pi / 2.0
                )

                difference = smallest_axis_angle_difference(
                    radial_angle,
                    stone_angle,
                )

                alignment = clamp(
                    1.0
                    - difference / (math.pi / 2.0),
                    0.0,
                    1.0,
                )

            weight = rectangle.area_grid

            orientation_quality += (
                alignment * weight
            )

            orientation_weight += weight

        orientation_score = (
            orientation_quality
            / orientation_weight
            * 100.0
            if orientation_weight
            else 0.0
        )

        adjacency_score = (
            self._outward_adjacency_progression_score(
                patio,
                placements,
            )
        )

        return clamp(
            orientation_score * 0.65
            + adjacency_score * 0.35,
            0.0,
            100.0,
        )

    def score_staggered_joints(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward short interrupted seams and penalize uninterrupted
        straight joint runs.
        """
        seams = shared_seam_segments(
            placements
        )

        if not seams:
            return 40.0

        merged = merge_collinear_edges(
            seam.edge
            for seam in seams
        )

        patio_span = max(
            patio.width_grid,
            patio.height_grid,
            1,
        )

        merged_lengths = [
            edge.length_grid
            for edge in merged
        ]

        longest = max(
            merged_lengths,
            default=0,
        )

        average = statistics.mean(
            merged_lengths
        )

        longest_ratio = longest / patio_span
        average_ratio = average / patio_span

        long_run_quality = clamp(
            1.0 - longest_ratio,
            0.0,
            1.0,
        )

        average_run_quality = clamp(
            1.0 - average_ratio * 2.0,
            0.0,
            1.0,
        )

        interruption_quality = (
            self._joint_interruption_score(
                placements
            )
        )

        four_corner_count = len(
            four_stone_meeting_points(
                placements,
                patio=patio,
            )
        )

        corner_quality = clamp(
            1.0
            - four_corner_count
            / max(len(placements), 1),
            0.0,
            1.0,
        )

        return clamp(
            (
                long_run_quality * 0.35
                + average_run_quality * 0.20
                + interruption_quality * 0.30
                + corner_quality * 0.15
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_pattern_variety(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward use of multiple sizes while avoiding dominance by
        a single stone type.
        """
        if not placements:
            return 0.0

        counts = count_stone_types(
            placements
        )

        total = len(placements)
        unique_types = len(counts)

        possible_types = 12

        type_diversity = clamp(
            unique_types / possible_types,
            0.0,
            1.0,
        )

        entropy = normalized_entropy(
            counts.values()
        )

        most_common_ratio = (
            max(counts.values())
            / total
        )

        dominance_quality = clamp(
            1.0 - most_common_ratio,
            0.0,
            1.0,
        )

        repeated_sequence_quality = (
            self._repeated_neighbor_sequence_quality(
                placements
            )
        )

        return clamp(
            (
                type_diversity * 0.30
                + entropy * 0.30
                + dominance_quality * 0.20
                + repeated_sequence_quality * 0.20
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_natural_transitions(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward neighboring stones whose areas differ gradually
        instead of jumping abruptly from very small to very large.
        """
        adjacent_pairs = edge_adjacent_pairs(
            placements
        )

        if not adjacent_pairs:
            return 40.0

        weighted_quality = 0.0
        total_contact = 0.0

        target_ratio = (
            self.config
            .natural_transition_best_ratio
        )

        for first, second, shared_length in adjacent_pairs:
            area_a = first.rectangle.area_grid
            area_b = second.rectangle.area_grid

            ratio = (
                min(area_a, area_b)
                / max(area_a, area_b)
            )

            if ratio >= target_ratio:
                transition_quality = 1.0
            else:
                transition_quality = (
                    ratio / target_ratio
                )

            contact_weight = max(
                shared_length,
                1,
            )

            weighted_quality += (
                transition_quality
                * contact_weight
            )

            total_contact += contact_weight

        adjacency_quality = (
            weighted_quality
            / total_contact
            if total_contact
            else 0.0
        )

        radial_size_progression = (
            self._radial_size_transition_score(
                placements
            )
        )

        return clamp(
            (
                adjacency_quality * 0.75
                + radial_size_progression * 0.25
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_visual_weight_balance(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward equal visual weight across opposite halves and
        quadrants of the patio.
        """
        center_offset = visual_balance_offset(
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

        center_quality = clamp(
            1.0
            - center_offset / maximum_offset,
            0.0,
            1.0,
        )

        quadrant_quality = (
            self._quadrant_balance_score(
                patio,
                placements,
            )
        )

        half_balance = (
            self._opposite_half_balance_score(
                patio,
                placements,
            )
        )

        return clamp(
            (
                center_quality * 0.45
                + quadrant_quality * 0.35
                + half_balance * 0.20
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_border_quality(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward a stable, varied border using appropriately sized
        stones with limited repetition.
        """
        border_data = []

        for placement in placements:
            contact = border_contact_length_grid(
                placement.rectangle,
                patio,
            )

            if contact > 0:
                border_data.append(
                    (placement, contact)
                )

        if not border_data:
            return 0.0

        maximum_area = max(
            placement.rectangle.area_grid
            for placement in placements
        )

        total_contact = sum(
            contact
            for _, contact in border_data
        )

        weighted_border_area = sum(
            placement.rectangle.area_grid
            * contact
            for placement, contact in border_data
        )

        average_area_ratio = (
            weighted_border_area
            / total_contact
            / maximum_area
        )

        target = (
            self.config
            .ideal_border_average_area_ratio
        )

        size_quality = triangular_preference(
            value=average_area_ratio,
            ideal=target,
            minimum=0.10,
            maximum=1.0,
        )

        border_counts = count_stone_types(
            placement
            for placement, _ in border_data
        )

        border_entropy = normalized_entropy(
            border_counts.values()
        )

        border_sequence_quality = (
            self._border_sequence_quality(
                patio,
                placements,
            )
        )

        corner_quality = (
            self._patio_corner_stone_quality(
                patio,
                placements,
            )
        )

        return clamp(
            (
                size_quality * 0.30
                + border_entropy * 0.25
                + border_sequence_quality * 0.30
                + corner_quality * 0.15
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_orientation_variety(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward a balanced mixture of horizontal and vertical
        rectangular stones.
        """
        horizontal_area = 0
        vertical_area = 0
        square_area = 0

        rotatable_type_counts: Dict[
            str,
            Set[bool]
        ] = {}

        for placement in placements:
            rectangle = placement.rectangle
            area = rectangle.area_grid

            if rectangle.width > rectangle.height:
                horizontal_area += area
            elif rectangle.height > rectangle.width:
                vertical_area += area
            else:
                square_area += area

            if rectangle.width != rectangle.height:
                rotatable_type_counts.setdefault(
                    placement.stone_name,
                    set(),
                ).add(placement.rotated)

        directional_total = (
            horizontal_area + vertical_area
        )

        if directional_total == 0:
            direction_balance = 0.75
        else:
            horizontal_ratio = (
                horizontal_area
                / directional_total
            )

            direction_balance = clamp(
                1.0
                - abs(
                    horizontal_ratio
                    - self.config
                    .ideal_orientation_balance
                )
                * 2.0,
                0.0,
                1.0,
            )

        if rotatable_type_counts:
            mixed_count = sum(
                len(values) > 1
                for values
                in rotatable_type_counts.values()
            )

            type_rotation_quality = (
                mixed_count
                / len(rotatable_type_counts)
            )
        else:
            type_rotation_quality = 0.5

        square_ratio = (
            square_area
            / sum(
                placement.rectangle.area_grid
                for placement in placements
            )
        )

        square_quality = clamp(
            1.0 - abs(square_ratio - 0.25),
            0.0,
            1.0,
        )

        return clamp(
            (
                direction_balance * 0.55
                + type_rotation_quality * 0.30
                + square_quality * 0.15
            )
            * 100.0,
            0.0,
            100.0,
        )

    def score_small_stone_distribution(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward small stones used as distributed transition pieces
        rather than concentrated clusters.
        """
        small_stones = [
            placement
            for placement in placements
            if (
                placement.rectangle.area_grid
                <= self.config
                .small_stone_area_threshold_grid
            )
        ]

        if not small_stones:
            return 75.0

        cluster_count = count_small_stone_clusters(
            small_stones,
            radius=(
                self.config
                .small_cluster_radius_grid
            ),
            minimum_cluster_size=3,
        )

        cluster_quality = clamp(
            1.0
            - cluster_count
            / max(len(small_stones), 1),
            0.0,
            1.0,
        )

        quadrant_quality = (
            self._small_stone_quadrant_distribution(
                patio,
                small_stones,
            )
        )

        adjacency_quality = (
            self._small_stone_adjacency_quality(
                small_stones
            )
        )

        return clamp(
            (
                cluster_quality * 0.45
                + quadrant_quality * 0.30
                + adjacency_quality * 0.25
            )
            * 100.0,
            0.0,
            100.0,
        )

    # =====================================================
    # Penalties
    # =====================================================

    def calculate_penalties(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> Tuple[
        Dict[str, float],
        Dict[str, float],
    ]:
        """Calculate final-score deductions and measurements."""
        penalty_config = self.config.penalties

        four_corner_count = len(
            four_stone_meeting_points(
                placements,
                patio=patio,
            )
        )

        same_type_contacts = (
            same_type_edge_adjacent_pairs(
                placements
            )
        )

        same_type_contact_count = len(
            same_type_contacts
        )

        longest_seam = (
            longest_continuous_seam_grid(
                placements
            )
        )

        excess_seam = max(
            0,
            longest_seam
            - penalty_config
            .long_seam_free_allowance_grid,
        )

        repeated_pattern_count = (
            count_repeated_local_patterns(
                placements,
                patio,
                window_size=(
                    self.config
                    .local_pattern_window_grid
                ),
            )
        )

        small_stones = [
            placement
            for placement in placements
            if (
                placement.rectangle.area_grid
                <= self.config
                .small_stone_area_threshold_grid
            )
        ]

        small_cluster_count = count_small_stone_clusters(
            small_stones,
            radius=(
                self.config
                .small_cluster_radius_grid
            ),
            minimum_cluster_size=3,
        )

        expected_area = (
            patio.width_grid
            * patio.height_grid
        )

        actual_area = total_covered_area_grid(
            placements
        )

        missing_area = max(
            0,
            expected_area - actual_area,
        )

        missing_percent = (
            missing_area
            / expected_area
            * 100.0
            if expected_area
            else 100.0
        )

        isolated_count = count_isolated_stones(
            placements
        )

        border_monotony = (
            self._border_monotony_measure(
                patio,
                placements,
            )
        )

        penalties = {
            "four_stone_meetings": (
                four_corner_count
                * penalty_config
                .four_stone_meeting_penalty
            ),
            "same_type_edge_contacts": (
                same_type_contact_count
                * penalty_config
                .same_type_edge_contact_penalty
            ),
            "excessive_long_seam": (
                excess_seam
                * penalty_config
                .long_seam_penalty_per_grid_unit
            ),
            "repeated_local_patterns": (
                repeated_pattern_count
                * penalty_config
                .repeated_local_pattern_penalty
            ),
            "small_stone_clusters": (
                small_cluster_count
                * penalty_config
                .excessive_small_stone_cluster_penalty
            ),
            "incomplete_coverage": (
                missing_percent
                * penalty_config
                .incomplete_coverage_penalty_per_percent
                if self.config.include_coverage_in_score
                else 0.0
            ),
            "isolated_stones": (
                isolated_count
                * penalty_config
                .isolated_stone_penalty
            ),
            "border_monotony": (
                border_monotony
                * penalty_config
                .border_monotony_penalty
            ),
        }

        measurements = {
            "four_stone_meeting_count": float(
                four_corner_count
            ),
            "same_type_edge_contact_count": float(
                same_type_contact_count
            ),
            "longest_seam_grid": float(
                longest_seam
            ),
            "longest_seam_ft": float(
                longest_seam * 0.5
            ),
            "repeated_local_pattern_count": float(
                repeated_pattern_count
            ),
            "small_stone_cluster_count": float(
                small_cluster_count
            ),
            "coverage_percent": float(
                100.0 - missing_percent
            ),
            "isolated_stone_count": float(
                isolated_count
            ),
            "border_monotony_measure": float(
                border_monotony
            ),
            "stone_count": float(
                len(placements)
            ),
        }

        return penalties, measurements

    # =====================================================
    # Internal scoring helpers
    # =====================================================

    def _weighted_average(
        self,
        components: Mapping[str, float],
    ) -> float:
        weights = self.config.weights.as_dict()

        total_weight = sum(
            weights.values()
        )

        weighted_sum = sum(
            clamp(
                components.get(name, 0.0),
                0.0,
                100.0,
            )
            * weight
            for name, weight in weights.items()
        )

        return weighted_sum / total_weight

    def _central_large_stone_bonus(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        patio_center = (
            patio.width_grid / 2.0,
            patio.height_grid / 2.0,
        )

        ranked = sorted(
            placements,
            key=lambda placement:
                placement.rectangle.area_grid,
            reverse=True,
        )

        count = max(
            1,
            round(
                len(ranked)
                * self.config
                .center_reference_percentile
            ),
        )

        largest = ranked[:count]

        maximum_distance = max(
            math.hypot(
                patio_center[0],
                patio_center[1],
            ),
            1.0,
        )

        qualities = []

        for placement in largest:
            center_x, center_y = (
                placement.center
            )

            distance = math.hypot(
                center_x - patio_center[0],
                center_y - patio_center[1],
            )

            qualities.append(
                clamp(
                    1.0
                    - distance / maximum_distance,
                    0.0,
                    1.0,
                )
            )

        return (
            statistics.mean(qualities)
            * 100.0
        )

    def _outward_adjacency_progression_score(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        pairs = edge_adjacent_pairs(
            placements
        )

        if not pairs:
            return 50.0

        center = (
            patio.width_grid / 2.0,
            patio.height_grid / 2.0,
        )

        qualities = []

        for first, second, shared_length in pairs:
            first_distance = math.hypot(
                first.center[0] - center[0],
                first.center[1] - center[1],
            )

            second_distance = math.hypot(
                second.center[0] - center[0],
                second.center[1] - center[1],
            )

            distance_difference = abs(
                first_distance - second_distance
            )

            size_difference = abs(
                first.rectangle.area_grid
                - second.rectangle.area_grid
            )

            normalized_size_difference = (
                size_difference
                / max(
                    first.rectangle.area_grid,
                    second.rectangle.area_grid,
                )
            )

            flow_quality = clamp(
                1.0
                - normalized_size_difference
                * 0.65,
                0.0,
                1.0,
            )

            if distance_difference > 0.5:
                flow_quality = min(
                    1.0,
                    flow_quality + 0.10,
                )

            qualities.extend(
                [flow_quality]
                * max(shared_length, 1)
            )

        return (
            statistics.mean(qualities)
            * 100.0
        )

    def _joint_interruption_score(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        seams = shared_seam_segments(
            placements
        )

        if not seams:
            return 0.5

        merged = merge_collinear_edges(
            seam.edge
            for seam in seams
        )

        total_original_length = sum(
            seam.length_grid
            for seam in seams
        )

        total_merged_length = sum(
            edge.length_grid
            for edge in merged
        )

        if total_original_length <= 0:
            return 0.5

        seam_count_quality = clamp(
            len(merged)
            / max(len(seams), 1),
            0.0,
            1.0,
        )

        fragmentation_quality = clamp(
            1.0
            - total_merged_length
            / max(
                total_original_length
                + len(seams),
                1,
            ),
            0.0,
            1.0,
        )

        return clamp(
            seam_count_quality * 0.55
            + fragmentation_quality * 0.45,
            0.0,
            1.0,
        )

    def _repeated_neighbor_sequence_quality(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        pairs = edge_adjacent_pairs(
            placements
        )

        if not pairs:
            return 0.5

        pair_counts: Dict[
            Tuple[str, str],
            int
        ] = {}

        for first, second, _ in pairs:
            key = tuple(
                sorted(
                    (
                        first.stone_name,
                        second.stone_name,
                    )
                )
            )

            pair_counts[key] = (
                pair_counts.get(key, 0)
                + 1
            )

        most_common = max(
            pair_counts.values()
        )

        repetition_ratio = (
            most_common / len(pairs)
        )

        return clamp(
            1.0 - repetition_ratio,
            0.0,
            1.0,
        )

    def _radial_size_transition_score(
        self,
        placements: Sequence[StonePlacement],
    ) -> float:
        """
        Reward a gradual movement from larger central stones toward
        moderately smaller exterior stones.
        """
        if len(placements) < 3:
            return 0.5

        layout_center = layout_center_of_area(
            placements
        )

        if layout_center is None:
            return 0.0

        radial_data = sorted(
            (
                math.hypot(
                    placement.center[0]
                    - layout_center[0],
                    placement.center[1]
                    - layout_center[1],
                ),
                placement.rectangle.area_grid,
            )
            for placement in placements
        )

        distances = [
            item[0]
            for item in radial_data
        ]

        areas = [
            item[1]
            for item in radial_data
        ]

        correlation = spearman_correlation(
            distances,
            areas,
        )

        # Ideal relationship is moderately negative:
        # as distance increases, average stone size decreases.
        ideal = -0.35

        quality = clamp(
            1.0
            - abs(correlation - ideal)
            / 1.35,
            0.0,
            1.0,
        )

        return quality

    def _quadrant_balance_score(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        center_x = patio.width_grid / 2.0
        center_y = patio.height_grid / 2.0

        quadrant_weights = [
            0.0,
            0.0,
            0.0,
            0.0,
        ]

        for placement in placements:
            x, y = placement.center
            area = placement.rectangle.area_grid

            if x < center_x and y < center_y:
                quadrant = 0
            elif x >= center_x and y < center_y:
                quadrant = 1
            elif x >= center_x and y >= center_y:
                quadrant = 2
            else:
                quadrant = 3

            quadrant_weights[quadrant] += area

        total = sum(
            quadrant_weights
        )

        if total <= 0:
            return 0.0

        ideal = total / 4.0

        deviation = sum(
            abs(value - ideal)
            for value in quadrant_weights
        )

        maximum_deviation = (
            total * 1.5
        )

        return clamp(
            1.0
            - deviation / maximum_deviation,
            0.0,
            1.0,
        )

    def _opposite_half_balance_score(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        center_x = patio.width_grid / 2.0
        center_y = patio.height_grid / 2.0

        left = 0.0
        right = 0.0
        top = 0.0
        bottom = 0.0

        for placement in placements:
            x, y = placement.center
            area = placement.rectangle.area_grid

            if x < center_x:
                left += area
            else:
                right += area

            if y < center_y:
                top += area
            else:
                bottom += area

        horizontal_quality = balance_pair(
            left,
            right,
        )

        vertical_quality = balance_pair(
            top,
            bottom,
        )

        return (
            horizontal_quality
            + vertical_quality
        ) / 2.0

    def _border_sequence_quality(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        sequences = border_stone_sequences(
            patio,
            placements,
        )

        if not sequences:
            return 0.0

        qualities = []

        for sequence in sequences.values():
            if len(sequence) < 2:
                qualities.append(0.75)
                continue

            repeats = sum(
                first.stone_name
                == second.stone_name
                for first, second in zip(
                    sequence,
                    sequence[1:],
                )
            )

            quality = clamp(
                1.0
                - repeats
                / max(len(sequence) - 1, 1),
                0.0,
                1.0,
            )

            qualities.append(quality)

        return statistics.mean(
            qualities
        )

    def _patio_corner_stone_quality(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        patio_corners = (
            GridPoint(0, 0),
            GridPoint(
                patio.width_grid,
                0,
            ),
            GridPoint(
                patio.width_grid,
                patio.height_grid,
            ),
            GridPoint(
                0,
                patio.height_grid,
            ),
        )

        corner_stones = []

        for corner in patio_corners:
            matching = [
                placement
                for placement in placements
                if corner
                in placement.rectangle.corners
            ]

            if matching:
                corner_stones.append(
                    matching[0]
                )

        if not corner_stones:
            return 0.0

        maximum_area = max(
            placement.rectangle.area_grid
            for placement in placements
        )

        qualities = [
            clamp(
                placement.rectangle.area_grid
                / maximum_area,
                0.0,
                1.0,
            )
            for placement in corner_stones
        ]

        coverage_quality = (
            len(corner_stones)
            / 4.0
        )

        return clamp(
            statistics.mean(qualities) * 0.65
            + coverage_quality * 0.35,
            0.0,
            1.0,
        )

    def _small_stone_quadrant_distribution(
        self,
        patio: Patio,
        small_stones: Sequence[StonePlacement],
    ) -> float:
        center_x = patio.width_grid / 2.0
        center_y = patio.height_grid / 2.0

        counts = [
            0,
            0,
            0,
            0,
        ]

        for placement in small_stones:
            x, y = placement.center

            if x < center_x and y < center_y:
                counts[0] += 1
            elif x >= center_x and y < center_y:
                counts[1] += 1
            elif x >= center_x and y >= center_y:
                counts[2] += 1
            else:
                counts[3] += 1

        return normalized_entropy(
            counts
        )

    def _small_stone_adjacency_quality(
        self,
        small_stones: Sequence[StonePlacement],
    ) -> float:
        if len(small_stones) < 2:
            return 1.0

        touching_pairs = 0
        possible_pairs = 0

        for index, first in enumerate(
            small_stones
        ):
            for second in small_stones[
                index + 1:
            ]:
                possible_pairs += 1

                if first.shares_edge_with(second):
                    touching_pairs += 1

        if possible_pairs == 0:
            return 1.0

        touching_ratio = (
            touching_pairs / possible_pairs
        )

        return clamp(
            1.0 - touching_ratio * 4.0,
            0.0,
            1.0,
        )

    def _border_monotony_measure(
        self,
        patio: Patio,
        placements: Sequence[StonePlacement],
    ) -> float:
        sequences = border_stone_sequences(
            patio,
            placements,
        )

        if not sequences:
            return 1.0

        monotony_values = []

        for sequence in sequences.values():
            if len(sequence) < 2:
                monotony_values.append(0.0)
                continue

            longest_run = 1
            current_run = 1

            for previous, current in zip(
                sequence,
                sequence[1:],
            ):
                if (
                    previous.stone_name
                    == current.stone_name
                ):
                    current_run += 1
                    longest_run = max(
                        longest_run,
                        current_run,
                    )
                else:
                    current_run = 1

            monotony_values.append(
                longest_run
                / len(sequence)
            )

        return statistics.mean(
            monotony_values
        )

    def _create_notes(
        self,
        *,
        components: Mapping[str, float],
        penalties: Mapping[str, float],
        measurements: Mapping[str, float],
        overall_score: float,
    ) -> Tuple[str, ...]:
        notes: List[str] = []

        ordered_components = sorted(
            components.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        if ordered_components:
            strongest_name, strongest_score = (
                ordered_components[0]
            )

            weakest_name, weakest_score = (
                ordered_components[-1]
            )

            notes.append(
                f"Strongest category: "
                f"{display_category_name(strongest_name)} "
                f"({strongest_score:.1f}/100)."
            )

            notes.append(
                f"Lowest category: "
                f"{display_category_name(weakest_name)} "
                f"({weakest_score:.1f}/100)."
            )

        active_penalties = {
            name: value
            for name, value in penalties.items()
            if value > 0.001
        }

        if active_penalties:
            largest_penalty_name, largest_penalty = max(
                active_penalties.items(),
                key=lambda item: item[1],
            )

            notes.append(
                f"Largest deduction: "
                f"{display_category_name(largest_penalty_name)} "
                f"(-{largest_penalty:.1f})."
            )
        else:
            notes.append(
                "No measurable rule-based deductions were applied."
            )

        four_meetings = measurements.get(
            "four_stone_meeting_count",
            0.0,
        )

        if four_meetings == 0:
            notes.append(
                "No four-stone corner meetings were detected."
            )

        same_contacts = measurements.get(
            "same_type_edge_contact_count",
            0.0,
        )

        if same_contacts == 0:
            notes.append(
                "No identical-size stones share an edge."
            )

        coverage = measurements.get(
            "coverage_percent",
            0.0,
        )

        if coverage >= 99.999:
            notes.append(
                "The patio area is completely covered."
            )

        notes.append(
            f"Overall artistic classification: "
            f"{score_grade(overall_score)}."
        )

        return tuple(notes)


# =========================================================
# General helper functions
# =========================================================

def count_stone_types(
    placements: Iterable[StonePlacement],
) -> Dict[str, int]:
    """Count placements by canonical stone name."""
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


def normalized_entropy(
    values: Iterable[int | float],
) -> float:
    """
    Return normalized Shannon entropy from 0.0 through 1.0.

    Zero-count categories are ignored.
    """
    positive_values = [
        float(value)
        for value in values
        if value > 0
    ]

    if not positive_values:
        return 0.0

    if len(positive_values) == 1:
        return 0.0

    total = sum(
        positive_values
    )

    probabilities = [
        value / total
        for value in positive_values
    ]

    entropy = -sum(
        probability
        * math.log(probability)
        for probability in probabilities
    )

    maximum_entropy = math.log(
        len(probabilities)
    )

    if maximum_entropy <= 0:
        return 0.0

    return clamp(
        entropy / maximum_entropy,
        0.0,
        1.0,
    )


def balance_pair(
    first: float,
    second: float,
) -> float:
    """Return a zero-to-one balance score for two quantities."""
    total = first + second

    if total <= 0:
        return 0.0

    return clamp(
        1.0
        - abs(first - second) / total,
        0.0,
        1.0,
    )


def triangular_preference(
    *,
    value: float,
    ideal: float,
    minimum: float,
    maximum: float,
) -> float:
    """
    Return a triangular quality score around an ideal value.

    The result is 1.0 at ideal and falls toward 0.0 at the
    configured minimum and maximum.
    """
    if minimum >= ideal or ideal >= maximum:
        raise ValueError(
            "Expected minimum < ideal < maximum."
        )

    if value <= minimum or value >= maximum:
        return 0.0

    if value == ideal:
        return 1.0

    if value < ideal:
        return (
            value - minimum
        ) / (
            ideal - minimum
        )

    return (
        maximum - value
    ) / (
        maximum - ideal
    )


def smallest_axis_angle_difference(
    first_angle: float,
    second_angle: float,
) -> float:
    """
    Return the smallest angular difference between two undirected
    axes. Horizontal at 0° is equivalent to 180°.
    """
    difference = abs(
        first_angle - second_angle
    ) % math.pi

    return min(
        difference,
        math.pi - difference,
    )


def spearman_correlation(
    first_values: Sequence[float],
    second_values: Sequence[float],
) -> float:
    """
    Return Spearman rank correlation.

    A basic tied-rank implementation is used to avoid external
    scientific-library dependencies.
    """
    if len(first_values) != len(second_values):
        raise ValueError(
            "Both value sequences must have equal length."
        )

    if len(first_values) < 2:
        return 0.0

    first_ranks = rank_values(
        first_values
    )

    second_ranks = rank_values(
        second_values
    )

    return pearson_correlation(
        first_ranks,
        second_ranks,
    )


def rank_values(
    values: Sequence[float],
) -> List[float]:
    """Return average ranks for values, including ties."""
    indexed = sorted(
        enumerate(values),
        key=lambda item: item[1],
    )

    ranks = [
        0.0
        for _ in values
    ]

    index = 0

    while index < len(indexed):
        end = index + 1

        while (
            end < len(indexed)
            and indexed[end][1]
            == indexed[index][1]
        ):
            end += 1

        average_rank = (
            index + 1 + end
        ) / 2.0

        for position in range(
            index,
            end,
        ):
            original_index = (
                indexed[position][0]
            )

            ranks[original_index] = (
                average_rank
            )

        index = end

    return ranks


def pearson_correlation(
    first_values: Sequence[float],
    second_values: Sequence[float],
) -> float:
    """Return Pearson correlation from -1.0 through 1.0."""
    if len(first_values) != len(second_values):
        raise ValueError(
            "Both sequences must have equal length."
        )

    if len(first_values) < 2:
        return 0.0

    first_mean = statistics.mean(
        first_values
    )

    second_mean = statistics.mean(
        second_values
    )

    numerator = sum(
        (first - first_mean)
        * (second - second_mean)
        for first, second in zip(
            first_values,
            second_values,
        )
    )

    first_variance = sum(
        (value - first_mean) ** 2
        for value in first_values
    )

    second_variance = sum(
        (value - second_mean) ** 2
        for value in second_values
    )

    denominator = math.sqrt(
        first_variance
        * second_variance
    )

    if denominator <= 0:
        return 0.0

    return clamp(
        numerator / denominator,
        -1.0,
        1.0,
    )


# =========================================================
# Small-stone analysis
# =========================================================

def count_small_stone_clusters(
    small_stones: Sequence[StonePlacement],
    *,
    radius: float,
    minimum_cluster_size: int = 3,
) -> int:
    """
    Count connected clusters of nearby small stones.

    Stones belong to the same cluster when their centers are
    within the supplied radius or they share an edge.
    """
    if minimum_cluster_size <= 1:
        raise ValueError(
            "minimum_cluster_size must be at least 2."
        )

    if radius <= 0:
        raise ValueError(
            "radius must be positive."
        )

    unvisited = set(
        range(len(small_stones))
    )

    cluster_count = 0

    while unvisited:
        starting = unvisited.pop()

        component = {
            starting
        }

        stack = [
            starting
        ]

        while stack:
            current_index = stack.pop()
            current = small_stones[
                current_index
            ]

            connected = []

            for other_index in tuple(
                unvisited
            ):
                other = small_stones[
                    other_index
                ]

                distance = math.hypot(
                    current.center[0]
                    - other.center[0],
                    current.center[1]
                    - other.center[1],
                )

                if (
                    distance <= radius
                    or current.shares_edge_with(other)
                ):
                    connected.append(
                        other_index
                    )

            for other_index in connected:
                unvisited.remove(
                    other_index
                )

                component.add(
                    other_index
                )

                stack.append(
                    other_index
                )

        if len(component) >= minimum_cluster_size:
            cluster_count += 1

    return cluster_count


# =========================================================
# Repeated-local-pattern analysis
# =========================================================

def count_repeated_local_patterns(
    placements: Sequence[StonePlacement],
    patio: Patio,
    *,
    window_size: int,
) -> int:
    """
    Count repeated local stone arrangements.

    Each window records the canonical stone names occupying its
    cells. Empty cells are included in the signature.
    """
    if window_size <= 0:
        raise ValueError(
            "window_size must be positive."
        )

    if (
        window_size > patio.width_grid
        or window_size > patio.height_grid
    ):
        return 0

    occupancy: Dict[
        GridPoint,
        str
    ] = {}

    for placement in placements:
        for cell in placement.rectangle.occupied_cells():
            occupancy[cell] = (
                placement.stone_name
            )

    signatures: Dict[
        Tuple[str, ...],
        int
    ] = {}

    stride = max(
        1,
        window_size // 2,
    )

    for y in range(
        0,
        patio.height_grid
        - window_size
        + 1,
        stride,
    ):
        for x in range(
            0,
            patio.width_grid
            - window_size
            + 1,
            stride,
        ):
            signature = tuple(
                occupancy.get(
                    GridPoint(
                        x + dx,
                        y + dy,
                    ),
                    ".",
                )
                for dy in range(window_size)
                for dx in range(window_size)
            )

            signatures[signature] = (
                signatures.get(
                    signature,
                    0,
                )
                + 1
            )

    return sum(
        count - 1
        for count in signatures.values()
        if count > 1
    )


# =========================================================
# Border analysis
# =========================================================

def border_stone_sequences(
    patio: Patio,
    placements: Sequence[StonePlacement],
) -> Dict[str, Tuple[StonePlacement, ...]]:
    """
    Return ordered stone sequences along each patio border.

    A stone touching two borders may appear in two sequences.
    """
    top = sorted(
        (
            placement
            for placement in placements
            if placement.rectangle.top == 0
        ),
        key=lambda placement:
            placement.rectangle.left,
    )

    right = sorted(
        (
            placement
            for placement in placements
            if (
                placement.rectangle.right
                == patio.width_grid
            )
        ),
        key=lambda placement:
            placement.rectangle.top,
    )

    bottom = sorted(
        (
            placement
            for placement in placements
            if (
                placement.rectangle.bottom
                == patio.height_grid
            )
        ),
        key=lambda placement:
            placement.rectangle.left,
        reverse=True,
    )

    left = sorted(
        (
            placement
            for placement in placements
            if placement.rectangle.left == 0
        ),
        key=lambda placement:
            placement.rectangle.top,
        reverse=True,
    )

    return {
        "top": tuple(top),
        "right": tuple(right),
        "bottom": tuple(bottom),
        "left": tuple(left),
    }


# =========================================================
# Isolation analysis
# =========================================================

def count_isolated_stones(
    placements: Sequence[StonePlacement],
) -> int:
    """
    Count stones that share no edge with another stone.

    In a fully tiled patio this should normally be zero.
    """
    isolated = 0

    for placement in placements:
        if not any(
            placement is not other
            and placement.shares_edge_with(other)
            for other in placements
        ):
            isolated += 1

    return isolated


# =========================================================
# Rating labels
# =========================================================

def score_grade(
    score: float,
) -> str:
    """Return a descriptive classification for a score."""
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


def display_category_name(
    name: str,
) -> str:
    """Convert a machine-readable score name to display text."""
    return name.replace(
        "_",
        " ",
    ).title()


def clamp(
    value: float,
    minimum: float,
    maximum: float,
) -> float:
    """Clamp a numeric value to an inclusive range."""
    return max(
        minimum,
        min(maximum, value),
    )


# =========================================================
# Convenience factory
# =========================================================

def create_default_scorer() -> PatioScorer:
    """Create the recommended patio scoring engine."""
    return PatioScorer(
        ScoringConfig(
            weights=ScoringWeights(
                center_weight=18.0,
                outward_flow=14.0,
                staggered_joints=17.0,
                pattern_variety=11.0,
                natural_transitions=11.0,
                visual_weight_balance=12.0,
                border_quality=10.0,
                orientation_variety=4.0,
                small_stone_distribution=3.0,
            ),
            penalties=PenaltyConfig(
                four_stone_meeting_penalty=12.0,
                same_type_edge_contact_penalty=4.0,
                long_seam_penalty_per_grid_unit=0.75,
                long_seam_free_allowance_grid=8,
                repeated_local_pattern_penalty=1.5,
                excessive_small_stone_cluster_penalty=2.5,
                incomplete_coverage_penalty_per_percent=2.0,
                isolated_stone_penalty=3.0,
                border_monotony_penalty=3.0,
            ),
            center_reference_percentile=0.35,
            small_stone_area_threshold_grid=8,
            large_stone_area_threshold_grid=18,
            natural_transition_best_ratio=0.60,
            local_pattern_window_grid=6,
            small_cluster_radius_grid=5.0,
            ideal_border_average_area_ratio=0.55,
            ideal_orientation_balance=0.50,
            include_coverage_in_score=True,
        )
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    from geometry import GridRectangle

    test_patio = Patio(
        width_ft=6.0,
        height_ft=5.0,
    )

    test_placements = (
        StonePlacement(
            placement_id=1,
            stone_name="2x3",
            rectangle=GridRectangle(
                x=3,
                y=2,
                width=4,
                height=6,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=2,
            stone_name="1.5x2",
            rectangle=GridRectangle(
                x=0,
                y=2,
                width=3,
                height=4,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=3,
            stone_name="1x2",
            rectangle=GridRectangle(
                x=7,
                y=2,
                width=2,
                height=4,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=4,
            stone_name="1.5x2",
            rectangle=GridRectangle(
                x=9,
                y=2,
                width=3,
                height=4,
            ),
            rotated=False,
        ),
        StonePlacement(
            placement_id=5,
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
            placement_id=6,
            stone_name="1x1.5",
            rectangle=GridRectangle(
                x=2,
                y=0,
                width=3,
                height=2,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=7,
            stone_name="1.5x2",
            rectangle=GridRectangle(
                x=5,
                y=0,
                width=3,
                height=2,
            ),
            rotated=True,
        ),
        StonePlacement(
            placement_id=8,
            stone_name="1x2",
            rectangle=GridRectangle(
                x=8,
                y=0,
                width=4,
                height=2,
            ),
            rotated=True,
        ),
    )

    scorer = create_default_scorer()

    result = scorer.score_layout(
        test_patio,
        test_placements,
    )

    print("Scoring module test")
    print("-" * 60)

    print(
        "Overall score:",
        f"{result.overall_score:.2f}/100",
    )

    print(
        "Rating:",
        f"{result.rating:.2f}/10",
    )

    print(
        "Grade:",
        result.grade,
    )

    print(
        "Weighted component total:",
        f"{result.weighted_component_total:.2f}",
    )

    print(
        "Total penalty:",
        f"{result.total_penalty:.2f}",
    )

    print("\nComponent scores")
    print("-" * 60)

    for name, value in (
        result.component_scores.items()
    ):
        print(
            f"{display_category_name(name):28s}"
            f"{value:7.2f}"
        )

    print("\nPenalties")
    print("-" * 60)

    for name, value in result.penalties.items():
        print(
            f"{display_category_name(name):28s}"
            f"-{value:6.2f}"
        )

    print("\nMeasurements")
    print("-" * 60)

    for name, value in (
        result.measurements.items()
    ):
        print(
            f"{display_category_name(name):28s}"
            f"{value:7.2f}"
        )

    print("\nNotes")
    print("-" * 60)

    for note in result.notes:
        print("-", note)
