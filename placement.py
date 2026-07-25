"""
=========================================================
placement.py

Project:
    Artistic Patio Generator

Purpose:
    Generate complete patio layouts through recursive,
    center-out placement and backtracking.

Responsibilities:
    - Select the next uncovered patio location.
    - Prefer center-out, flowing placement.
    - Prefer larger stones near the patio center.
    - Use valid stone rotations.
    - Construct candidate placements.
    - Validate candidates through constraints.py.
    - Update and restore inventory during backtracking.
    - Track recursive-search statistics.
    - Return complete or best partial layouts.
    - Support reproducible random seeds.

This module does not calculate the final artistic rating.
That responsibility belongs to scoring.py.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import (
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from constraints import (
    ConstraintEngine,
    ConstraintResult,
    LayoutState,
    create_default_constraint_engine,
)
from geometry import (
    GridPoint,
    GridRectangle,
    StonePlacement,
    build_cell_occupancy_map,
    coverage_ratio,
    fits_inside_patio,
    patio_rectangle,
    total_covered_area_grid,
)
from inventory import (
    StoneInventory,
    StoneOrientation,
    create_default_inventory,
)
from settings import Patio, Stone
from spiral import (
    SpiralConfig,
    SpiralGenerator,
    alternate_spiral_config,
    create_default_spiral,
)


# =========================================================
# Exceptions
# =========================================================

class PlacementError(Exception):
    """Base exception for placement-engine errors."""


class SearchLimitReached(PlacementError):
    """Raised internally when a search limit is reached."""


# =========================================================
# Search configuration
# =========================================================

@dataclass(frozen=True)
class PlacementConfig:
    """
    Configuration for recursive patio generation.

    random_seed:
        Makes generation repeatable when supplied.

    maximum_nodes:
        Maximum recursive candidate attempts.

    maximum_seconds:
        Maximum search duration. None disables the time limit.

    maximum_backtracks:
        Maximum number of rejected recursive branches.

    prefer_large_stones:
        Favors larger stones, especially near the center.

    large_stone_center_weight:
        Controls how strongly large stones are favored near the
        patio center.

    stone_size_randomness:
        Adds controlled variation to the stone-size ordering.

    orientation_randomness:
        Occasionally reverses orientation preference.

    anchor_randomness:
        Adds local variation to candidate anchor ordering.

    maximum_candidates_per_step:
        Limits branching at each recursive level. None means no
        explicit candidate limit.

    use_first_uncovered_cell:
        Selects a required uncovered cell and generates placements
        that cover it. This greatly reduces search complexity.

    require_candidate_to_cover_target:
        Every candidate must cover the current target cell.

    retain_best_partial:
        Saves the deepest partial layout encountered.

    stop_at_first_complete:
        Return immediately when the first valid complete layout
        is found.

    prefer_edge_contact:
        Favors placements sharing longer boundaries with already
        placed stones.

    prefer_fewer_new_frontier_edges:
        Favors placements that fit into existing spaces rather
        than producing many new exposed edges.

    use_constraint_warnings_in_ordering:
        Penalizes candidates that produce warnings even when the
        warnings do not make the candidate illegal.
    """

    random_seed: Optional[int] = None

    maximum_nodes: int = 500_000

    maximum_seconds: Optional[float] = 90.0

    maximum_backtracks: int = 250_000

    prefer_large_stones: bool = True

    large_stone_center_weight: float = 2.0

    stone_size_randomness: float = 0.15

    orientation_randomness: float = 0.10

    anchor_randomness: float = 0.08

    maximum_candidates_per_step: Optional[int] = 80

    use_first_uncovered_cell: bool = True

    require_candidate_to_cover_target: bool = True

    retain_best_partial: bool = True

    stop_at_first_complete: bool = True

    prefer_edge_contact: bool = True

    prefer_fewer_new_frontier_edges: bool = True

    use_constraint_warnings_in_ordering: bool = True

    def __post_init__(self) -> None:
        if self.maximum_nodes <= 0:
            raise ValueError(
                "maximum_nodes must be greater than zero."
            )

        if (
            self.maximum_seconds is not None
            and self.maximum_seconds <= 0
        ):
            raise ValueError(
                "maximum_seconds must be positive or None."
            )

        if self.maximum_backtracks <= 0:
            raise ValueError(
                "maximum_backtracks must be greater than zero."
            )

        if self.large_stone_center_weight < 0:
            raise ValueError(
                "large_stone_center_weight cannot be negative."
            )

        for value, label in (
            (
                self.stone_size_randomness,
                "stone_size_randomness",
            ),
            (
                self.orientation_randomness,
                "orientation_randomness",
            ),
            (
                self.anchor_randomness,
                "anchor_randomness",
            ),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{label} must be between 0.0 and 1.0."
                )

        if (
            self.maximum_candidates_per_step is not None
            and self.maximum_candidates_per_step <= 0
        ):
            raise ValueError(
                "maximum_candidates_per_step must be "
                "positive or None."
            )


# =========================================================
# Search statistics
# =========================================================

@dataclass
class PlacementStatistics:
    """Tracks one recursive-search attempt."""

    start_time: float = field(
        default_factory=time.perf_counter
    )

    finish_time: Optional[float] = None

    nodes_visited: int = 0

    placements_tested: int = 0

    placements_accepted: int = 0

    placements_rejected: int = 0

    backtracks: int = 0

    deepest_placement_count: int = 0

    greatest_covered_area_grid: int = 0

    complete_solutions_found: int = 0

    stopped_by_node_limit: bool = False

    stopped_by_time_limit: bool = False

    stopped_by_backtrack_limit: bool = False

    @property
    def elapsed_seconds(self) -> float:
        """Return elapsed search time."""
        ending = (
            self.finish_time
            if self.finish_time is not None
            else time.perf_counter()
        )

        return ending - self.start_time

    @property
    def stopped_by_limit(self) -> bool:
        """Return whether any configured limit stopped the search."""
        return (
            self.stopped_by_node_limit
            or self.stopped_by_time_limit
            or self.stopped_by_backtrack_limit
        )

    def finish(self) -> None:
        """Record search completion time."""
        self.finish_time = time.perf_counter()


# =========================================================
# Candidate placement
# =========================================================

@dataclass(frozen=True)
class PlacementCandidate:
    """
    One candidate stone placement and its local ordering score.

    Lower ordering scores are tried first.
    """

    placement: StonePlacement

    orientation: StoneOrientation

    target_cell: GridPoint

    ordering_score: float

    validation: ConstraintResult

    shared_edge_grid: int = 0

    exposed_edge_grid: int = 0


# =========================================================
# Placement result
# =========================================================

@dataclass(frozen=True)
class PlacementResult:
    """Result returned by PatioPlacementEngine.generate()."""

    completed: bool

    layout: LayoutState

    statistics: PlacementStatistics

    random_seed: Optional[int]

    message: str

    @property
    def placement_count(self) -> int:
        """Return number of stones in the returned layout."""
        return len(self.layout.placements)

    @property
    def coverage_ratio(self) -> float:
        """Return covered patio proportion."""
        return coverage_ratio(
            self.layout.placements,
            self.layout.patio,
        )

    @property
    def covered_area_grid(self) -> int:
        """Return covered area in grid cells."""
        return total_covered_area_grid(
            self.layout.placements
        )


# =========================================================
# Placement engine
# =========================================================

class PatioPlacementEngine:
    """
    Recursive center-out patio layout generator.

    The engine selects an uncovered target cell according to
    center-out ordering, creates candidate stones that cover the
    target, validates them, and recursively continues.

    Using a required target cell avoids testing every stone at
    every possible location and helps guarantee full coverage.
    """

    def __init__(
        self,
        patio: Patio,
        inventory: Optional[StoneInventory] = None,
        constraint_engine: Optional[
            ConstraintEngine
        ] = None,
        spiral: Optional[SpiralGenerator] = None,
        config: Optional[PlacementConfig] = None,
    ) -> None:
        self.patio = patio

        self.inventory = (
            inventory
            if inventory is not None
            else create_default_inventory()
        )

        self.constraint_engine = (
            constraint_engine
            if constraint_engine is not None
            else create_default_constraint_engine()
        )

        self.config = config or PlacementConfig()

        self.spiral = (
            spiral
            if spiral is not None
            else create_default_spiral(
                patio,
                seed=self.config.random_seed,
            )
        )

        self._rng = random.Random(
            self.config.random_seed
        )

        self._patio_rectangle = patio_rectangle(
            patio
        )

        self._target_order = self._create_target_order()

        self._best_partial_state = LayoutState(
            patio=patio
        )

        self._best_partial_area = 0

        self._next_placement_id = 1

        self.statistics = PlacementStatistics()

    # -----------------------------------------------------
    # Public generation
    # -----------------------------------------------------

    def generate(
        self,
        initial_state: Optional[LayoutState] = None,
    ) -> PlacementResult:
        """
        Attempt to generate one complete patio pattern.

        If the search reaches a configured limit, the returned
        result may contain the best partial layout found.
        """
        self.statistics = PlacementStatistics()

        self._best_partial_state = LayoutState(
            patio=self.patio
        )

        self._best_partial_area = 0

        self.inventory.reset()

        if initial_state is None:
            state = LayoutState(
                patio=self.patio
            )
        else:
            self._validate_initial_state(
                initial_state
            )

            state = initial_state.clone()

            for placement in state.placements:
                self.inventory.use(
                    placement.stone_name
                )

        self._next_placement_id = (
            max(
                (
                    placement.placement_id
                    for placement in state.placements
                ),
                default=0,
            )
            + 1
        )

        self._record_best_partial(state)

        completed = False

        try:
            completed = self._search(state)

        except SearchLimitReached:
            completed = False

        self.statistics.finish()

        if completed:
            result_state = state.clone()

            message = (
                "A complete patio layout was generated."
            )

        elif self.config.retain_best_partial:
            result_state = (
                self._best_partial_state.clone()
            )

            message = (
                "No complete layout was found within the "
                "configured search limits. The best partial "
                "layout is returned."
            )

        else:
            result_state = state.clone()

            message = (
                "No complete layout was found within the "
                "configured search limits."
            )

        return PlacementResult(
            completed=completed,
            layout=result_state,
            statistics=self.statistics,
            random_seed=self.config.random_seed,
            message=message,
        )

    # -----------------------------------------------------
    # Recursive search
    # -----------------------------------------------------

    def _search(
        self,
        state: LayoutState,
    ) -> bool:
        """Perform recursive backtracking search."""
        self._check_search_limits()

        self.statistics.nodes_visited += 1

        covered_area = total_covered_area_grid(
            state.placements
        )

        patio_area = (
            self.patio.width_grid
            * self.patio.height_grid
        )

        if covered_area == patio_area:
            complete_validation = (
                self.constraint_engine
                .validate_complete_layout(state)
            )

            if complete_validation.is_valid:
                self.statistics.complete_solutions_found += 1
                return True

            return False

        self._record_best_partial(state)

        target = self._select_target_cell(state)

        if target is None:
            return False

        candidates = self._create_candidates(
            target=target,
            state=state,
        )

        if not candidates:
            self.statistics.backtracks += 1
            self._check_search_limits()
            return False

        for candidate in candidates:
            self._check_search_limits()

            placement = candidate.placement

            state.add(placement)
            self.inventory.use(
                placement.stone_name
            )

            self.statistics.placements_accepted += 1

            old_next_id = self._next_placement_id
            self._next_placement_id += 1

            if self._search(state):
                return True

            self._next_placement_id = old_next_id

            state.remove(placement)
            self.inventory.release(
                placement.stone_name
            )

            self.statistics.backtracks += 1

            self._check_search_limits()

        return False

    # -----------------------------------------------------
    # Target-cell selection
    # -----------------------------------------------------

    def _create_target_order(
        self,
    ) -> Tuple[GridPoint, ...]:
        """
        Create center-out patio cell order.

        A 1 x 1-grid-cell footprint is used because target points
        represent patio cells, not actual stone dimensions.
        """
        raw_positions = self.spiral.generate(
            stone_width_grid=1,
            stone_height_grid=1,
        )

        return tuple(
            GridPoint(x, y)
            for x, y in raw_positions
        )

    def _select_target_cell(
        self,
        state: LayoutState,
    ) -> Optional[GridPoint]:
        """
        Select the next uncovered cell.

        After the first placement, preference is given to uncovered
        cells adjacent to the existing layout while preserving the
        center-out order.
        """
        occupancy = build_cell_occupancy_map(
            state.placements
        )

        if not occupancy:
            for point in self._target_order:
                if point not in occupancy:
                    return point

            return None

        frontier = self._uncovered_frontier_cells(
            occupancy
        )

        if frontier:
            for point in self._target_order:
                if (
                    point in frontier
                    and point not in occupancy
                ):
                    return point

        for point in self._target_order:
            if point not in occupancy:
                return point

        return None

    def _uncovered_frontier_cells(
        self,
        occupancy: Dict[
            GridPoint,
            StonePlacement,
        ],
    ) -> Set[GridPoint]:
        """
        Return empty patio cells sharing an edge with placed stones.
        """
        frontier: Set[GridPoint] = set()

        for occupied_cell in occupancy:
            for dx, dy in (
                (0, -1),
                (1, 0),
                (0, 1),
                (-1, 0),
            ):
                neighbor = GridPoint(
                    occupied_cell.x + dx,
                    occupied_cell.y + dy,
                )

                if not self._cell_inside_patio(
                    neighbor
                ):
                    continue

                if neighbor not in occupancy:
                    frontier.add(neighbor)

        return frontier

    # -----------------------------------------------------
    # Candidate generation
    # -----------------------------------------------------

    def _create_candidates(
        self,
        target: GridPoint,
        state: LayoutState,
    ) -> Tuple[PlacementCandidate, ...]:
        """
        Generate legal candidate placements covering target.
        """
        candidates: List[PlacementCandidate] = []

        stone_order = self._ordered_stones(
            target=target,
            state=state,
        )

        for stone in stone_order:
            if not self.inventory.is_available(
                stone.name
            ):
                continue

            orientations = list(
                self.inventory.orientations_for(
                    stone
                )
            )

            self._order_orientations(
                orientations,
                target=target,
            )

            for orientation in orientations:
                anchors = self._anchors_covering_target(
                    target=target,
                    orientation=orientation,
                )

                anchors = self._order_anchors(
                    anchors=anchors,
                    target=target,
                    orientation=orientation,
                    state=state,
                )

                for x, y in anchors:
                    self.statistics.placements_tested += 1

                    placement = StonePlacement(
                        placement_id=(
                            self._next_placement_id
                        ),
                        stone_name=stone.name,
                        rectangle=GridRectangle(
                            x=x,
                            y=y,
                            width=(
                                orientation.width_grid
                            ),
                            height=(
                                orientation.height_grid
                            ),
                        ),
                        rotated=orientation.rotated,
                    )

                    validation = (
                        self.constraint_engine.validate(
                            placement,
                            state,
                        )
                    )

                    if not validation.is_valid:
                        self.statistics.placements_rejected += 1
                        continue

                    shared_edge = (
                        self._shared_edge_with_layout(
                            placement,
                            state,
                        )
                    )

                    exposed_edge = (
                        self._exposed_edge_length(
                            placement,
                            state,
                        )
                    )

                    ordering_score = (
                        self._candidate_ordering_score(
                            placement=placement,
                            orientation=orientation,
                            target=target,
                            validation=validation,
                            shared_edge_grid=shared_edge,
                            exposed_edge_grid=exposed_edge,
                            state=state,
                        )
                    )

                    candidates.append(
                        PlacementCandidate(
                            placement=placement,
                            orientation=orientation,
                            target_cell=target,
                            ordering_score=ordering_score,
                            validation=validation,
                            shared_edge_grid=shared_edge,
                            exposed_edge_grid=exposed_edge,
                        )
                    )

        candidates.sort(
            key=lambda candidate:
                candidate.ordering_score
        )

        limit = (
            self.config.maximum_candidates_per_step
        )

        if limit is not None:
            candidates = candidates[:limit]

        return tuple(candidates)

    def _ordered_stones(
        self,
        target: GridPoint,
        state: LayoutState,
    ) -> List[Stone]:
        """
        Order available stone types for the current target.

        Large stones are emphasized near the center. Smaller stones
        gradually become more competitive near the border and while
        filling constrained remaining spaces.
        """
        stones = list(
            self.inventory.available_stones()
        )

        patio_center = (
            self.patio.width_grid / 2.0,
            self.patio.height_grid / 2.0,
        )

        target_distance = math.hypot(
            target.x + 0.5 - patio_center[0],
            target.y + 0.5 - patio_center[1],
        )

        maximum_distance = max(
            math.hypot(
                patio_center[0],
                patio_center[1],
            ),
            1.0,
        )

        normalized_distance = min(
            1.0,
            target_distance / maximum_distance,
        )

        scored_stones = []

        for stone in stones:
            area = (
                stone.width_grid
                * stone.height_grid
            )

            center_preference = (
                -area
                * (1.0 - normalized_distance)
                * self.config
                .large_stone_center_weight
            )

            border_small_stone_preference = (
                area
                * normalized_distance
                * 0.15
            )

            random_value = self._rng.uniform(
                -self.config.stone_size_randomness,
                self.config.stone_size_randomness,
            )

            score = (
                center_preference
                + border_small_stone_preference
                + random_value
            )

            scored_stones.append(
                (
                    score,
                    stone,
                )
            )

        scored_stones.sort(
            key=lambda item: item[0]
        )

        return [
            stone
            for _, stone in scored_stones
        ]

    def _order_orientations(
        self,
        orientations: List[StoneOrientation],
        *,
        target: GridPoint,
    ) -> None:
        """
        Order stone orientations.

        Orientation preference gently follows the patio's dominant
        radial direction from the center.
        """
        if len(orientations) < 2:
            return

        patio_center_x = (
            self.patio.width_grid / 2.0
        )

        patio_center_y = (
            self.patio.height_grid / 2.0
        )

        horizontal_distance = abs(
            target.x + 0.5 - patio_center_x
        )

        vertical_distance = abs(
            target.y + 0.5 - patio_center_y
        )

        if horizontal_distance >= vertical_distance:
            orientations.sort(
                key=lambda orientation:
                    orientation.width_grid,
                reverse=True,
            )
        else:
            orientations.sort(
                key=lambda orientation:
                    orientation.height_grid,
                reverse=True,
            )

        if (
            self._rng.random()
            < self.config.orientation_randomness
        ):
            orientations.reverse()

    def _anchors_covering_target(
        self,
        target: GridPoint,
        orientation: StoneOrientation,
    ) -> List[Tuple[int, int]]:
        """
        Return every valid anchor for which the stone covers target.
        """
        anchors: List[Tuple[int, int]] = []

        minimum_x = (
            target.x
            - orientation.width_grid
            + 1
        )

        maximum_x = target.x

        minimum_y = (
            target.y
            - orientation.height_grid
            + 1
        )

        maximum_y = target.y

        for y in range(
            minimum_y,
            maximum_y + 1,
        ):
            for x in range(
                minimum_x,
                maximum_x + 1,
            ):
                rectangle = GridRectangle(
                    x=x,
                    y=y,
                    width=orientation.width_grid,
                    height=orientation.height_grid,
                )

                if fits_inside_patio(
                    rectangle,
                    self.patio,
                ):
                    anchors.append((x, y))

        return anchors

    def _order_anchors(
        self,
        anchors: Sequence[Tuple[int, int]],
        *,
        target: GridPoint,
        orientation: StoneOrientation,
        state: LayoutState,
    ) -> List[Tuple[int, int]]:
        """
        Order anchors by center-out flow and local fit.
        """
        patio_center_x = (
            self.patio.width_grid / 2.0
        )

        patio_center_y = (
            self.patio.height_grid / 2.0
        )

        scored = []

        for x, y in anchors:
            rectangle = GridRectangle(
                x=x,
                y=y,
                width=orientation.width_grid,
                height=orientation.height_grid,
            )

            center_x, center_y = rectangle.center

            center_distance = math.hypot(
                center_x - patio_center_x,
                center_y - patio_center_y,
            )

            radial_alignment = (
                self._radial_alignment_cost(
                    rectangle
                )
            )

            contact_score = (
                -self._rectangle_shared_edge_with_layout(
                    rectangle,
                    state,
                )
                if self.config.prefer_edge_contact
                else 0.0
            )

            random_cost = self._rng.uniform(
                -self.config.anchor_randomness,
                self.config.anchor_randomness,
            )

            score = (
                center_distance
                + radial_alignment * 0.25
                + contact_score * 0.40
                + random_cost
            )

            scored.append(
                (
                    score,
                    x,
                    y,
                )
            )

        scored.sort(
            key=lambda item: item[0]
        )

        return [
            (x, y)
            for _, x, y in scored
        ]

    # -----------------------------------------------------
    # Candidate scoring
    # -----------------------------------------------------

    def _candidate_ordering_score(
        self,
        placement: StonePlacement,
        orientation: StoneOrientation,
        target: GridPoint,
        validation: ConstraintResult,
        shared_edge_grid: int,
        exposed_edge_grid: int,
        state: LayoutState,
    ) -> float:
        """
        Calculate local search-order score.

        This is not the final artistic pattern rating.
        """
        rectangle = placement.rectangle

        patio_center = (
            self.patio.width_grid / 2.0,
            self.patio.height_grid / 2.0,
        )

        center_distance = rectangle.distance_to_center(
            patio_center[0],
            patio_center[1],
        )

        area = rectangle.area_grid

        maximum_center_distance = max(
            math.hypot(
                patio_center[0],
                patio_center[1],
            ),
            1.0,
        )

        normalized_center_distance = (
            center_distance
            / maximum_center_distance
        )

        large_center_reward = (
            -area
            * (1.0 - normalized_center_distance)
            * self.config
            .large_stone_center_weight
        )

        shared_edge_reward = (
            -shared_edge_grid * 1.25
            if self.config.prefer_edge_contact
            else 0.0
        )

        exposed_edge_penalty = (
            exposed_edge_grid * 0.15
            if self.config
            .prefer_fewer_new_frontier_edges
            else 0.0
        )

        warning_penalty = 0.0

        if (
            self.config
            .use_constraint_warnings_in_ordering
        ):
            warning_penalty = (
                len(validation.warnings) * 5.0
            )

        radial_cost = self._radial_alignment_cost(
            rectangle
        )

        small_stone_early_penalty = 0.0

        if not state.placements:
            maximum_available_area = max(
                stone.width_grid
                * stone.height_grid
                for stone
                in self.inventory.available_stones()
            )

            small_stone_early_penalty = (
                maximum_available_area - area
            ) * 2.0

        random_cost = self._rng.uniform(
            -0.20,
            0.20,
        )

        return (
            large_center_reward
            + shared_edge_reward
            + exposed_edge_penalty
            + warning_penalty
            + radial_cost
            + small_stone_early_penalty
            + random_cost
        )

    def _radial_alignment_cost(
        self,
        rectangle: GridRectangle,
    ) -> float:
        """
        Measure whether a rectangle's long direction follows the
        center-out radial direction.

        Lower values are preferred.
        """
        patio_center_x = (
            self.patio.width_grid / 2.0
        )

        patio_center_y = (
            self.patio.height_grid / 2.0
        )

        stone_center_x, stone_center_y = (
            rectangle.center
        )

        dx = abs(
            stone_center_x - patio_center_x
        )

        dy = abs(
            stone_center_y - patio_center_y
        )

        stone_is_horizontal = (
            rectangle.width >= rectangle.height
        )

        radial_is_horizontal = dx >= dy

        if stone_is_horizontal == radial_is_horizontal:
            return 0.0

        return 1.0

    # -----------------------------------------------------
    # Edge measurements
    # -----------------------------------------------------

    def _shared_edge_with_layout(
        self,
        placement: StonePlacement,
        state: LayoutState,
    ) -> int:
        """Return total shared edge length with existing stones."""
        return sum(
            placement.shared_edge_length_grid(
                existing
            )
            for existing in state.placements
        )

    def _rectangle_shared_edge_with_layout(
        self,
        rectangle: GridRectangle,
        state: LayoutState,
    ) -> int:
        """Return shared edge length for a raw rectangle."""
        return sum(
            rectangle.shared_edge_length_grid(
                existing.rectangle
            )
            for existing in state.placements
        )

    def _exposed_edge_length(
        self,
        placement: StonePlacement,
        state: LayoutState,
    ) -> int:
        """
        Return candidate perimeter not touching existing stones
        or the patio border.
        """
        rectangle = placement.rectangle

        shared_with_stones = (
            self._shared_edge_with_layout(
                placement,
                state,
            )
        )

        border_contact = 0

        if rectangle.left == 0:
            border_contact += rectangle.height

        if (
            rectangle.right
            == self.patio.width_grid
        ):
            border_contact += rectangle.height

        if rectangle.top == 0:
            border_contact += rectangle.width

        if (
            rectangle.bottom
            == self.patio.height_grid
        ):
            border_contact += rectangle.width

        return max(
            0,
            rectangle.perimeter_grid()
            - shared_with_stones
            - border_contact,
        )

    # -----------------------------------------------------
    # Best partial state
    # -----------------------------------------------------

    def _record_best_partial(
        self,
        state: LayoutState,
    ) -> None:
        """Save the deepest or most-covered partial layout."""
        covered_area = total_covered_area_grid(
            state.placements
        )

        placement_count = len(
            state.placements
        )

        if covered_area > self._best_partial_area:
            self._best_partial_area = covered_area
            self._best_partial_state = state.clone()

        self.statistics.greatest_covered_area_grid = max(
            self.statistics.greatest_covered_area_grid,
            covered_area,
        )

        self.statistics.deepest_placement_count = max(
            self.statistics.deepest_placement_count,
            placement_count,
        )

    # -----------------------------------------------------
    # Search limits
    # -----------------------------------------------------

    def _check_search_limits(self) -> None:
        """Stop recursion when a configured limit is reached."""
        if (
            self.statistics.nodes_visited
            >= self.config.maximum_nodes
        ):
            self.statistics.stopped_by_node_limit = True
            raise SearchLimitReached(
                "Maximum node count reached."
            )

        if (
            self.statistics.backtracks
            >= self.config.maximum_backtracks
        ):
            self.statistics.stopped_by_backtrack_limit = True
            raise SearchLimitReached(
                "Maximum backtrack count reached."
            )

        if self.config.maximum_seconds is not None:
            if (
                self.statistics.elapsed_seconds
                >= self.config.maximum_seconds
            ):
                self.statistics.stopped_by_time_limit = True
                raise SearchLimitReached(
                    "Maximum search time reached."
                )

    # -----------------------------------------------------
    # Validation helpers
    # -----------------------------------------------------

    def _validate_initial_state(
        self,
        state: LayoutState,
    ) -> None:
        """Validate an optional starting layout."""
        if (
            state.patio.width_grid
            != self.patio.width_grid
            or state.patio.height_grid
            != self.patio.height_grid
        ):
            raise PlacementError(
                "The initial state's patio dimensions do "
                "not match the placement engine patio."
            )

        validation = (
            self.constraint_engine
            .validate_complete_layout(state)
        )

        if not validation.is_valid:
            messages = "; ".join(
                issue.message
                for issue in validation.errors
            )

            raise PlacementError(
                "The initial layout is invalid: "
                + messages
            )

        required_counts: Dict[str, int] = {}

        for placement in state.placements:
            required_counts[
                placement.stone_name
            ] = (
                required_counts.get(
                    placement.stone_name,
                    0,
                )
                + 1
            )

        for stone_name, quantity in (
            required_counts.items()
        ):
            if not self.inventory.is_available(
                stone_name,
                quantity,
            ):
                raise PlacementError(
                    f"The initial layout requires "
                    f"{quantity} stone(s) of type "
                    f"{stone_name}, but the inventory "
                    "does not contain enough."
                )

    def _cell_inside_patio(
        self,
        point: GridPoint,
    ) -> bool:
        """Return whether a grid cell lies inside the patio."""
        return (
            0 <= point.x < self.patio.width_grid
            and 0 <= point.y < self.patio.height_grid
        )


# =========================================================
# Multi-attempt generator
# =========================================================

@dataclass(frozen=True)
class GenerationAttempt:
    """One pattern-generation attempt."""

    attempt_number: int

    seed: Optional[int]

    result: PlacementResult


def generate_multiple_attempts(
    patio: Patio,
    *,
    attempt_count: int,
    base_seed: Optional[int] = None,
    inventory: Optional[StoneInventory] = None,
    constraint_engine: Optional[
        ConstraintEngine
    ] = None,
    placement_config: Optional[
        PlacementConfig
    ] = None,
) -> Tuple[GenerationAttempt, ...]:
    """
    Generate multiple independent layout attempts.

    This function is not yet the final 20-pattern optimizer.
    optimizer.py will generate many candidates, score them,
    remove duplicates, and retain the highest-rated twenty.
    """
    if attempt_count <= 0:
        raise ValueError(
            "attempt_count must be greater than zero."
        )

    attempts: List[GenerationAttempt] = []

    for attempt_number in range(
        1,
        attempt_count + 1,
    ):
        seed = (
            None
            if base_seed is None
            else base_seed + attempt_number
        )

        spiral_config = alternate_spiral_config(
            attempt_number,
            base_seed=base_seed,
        )

        spiral = SpiralGenerator(
            patio=patio,
            config=spiral_config,
        )

        if placement_config is None:
            current_config = PlacementConfig(
                random_seed=seed
            )
        else:
            current_config = PlacementConfig(
                random_seed=seed,
                maximum_nodes=(
                    placement_config.maximum_nodes
                ),
                maximum_seconds=(
                    placement_config.maximum_seconds
                ),
                maximum_backtracks=(
                    placement_config.maximum_backtracks
                ),
                prefer_large_stones=(
                    placement_config.prefer_large_stones
                ),
                large_stone_center_weight=(
                    placement_config
                    .large_stone_center_weight
                ),
                stone_size_randomness=(
                    placement_config
                    .stone_size_randomness
                ),
                orientation_randomness=(
                    placement_config
                    .orientation_randomness
                ),
                anchor_randomness=(
                    placement_config.anchor_randomness
                ),
                maximum_candidates_per_step=(
                    placement_config
                    .maximum_candidates_per_step
                ),
                use_first_uncovered_cell=(
                    placement_config
                    .use_first_uncovered_cell
                ),
                require_candidate_to_cover_target=(
                    placement_config
                    .require_candidate_to_cover_target
                ),
                retain_best_partial=(
                    placement_config.retain_best_partial
                ),
                stop_at_first_complete=(
                    placement_config
                    .stop_at_first_complete
                ),
                prefer_edge_contact=(
                    placement_config.prefer_edge_contact
                ),
                prefer_fewer_new_frontier_edges=(
                    placement_config
                    .prefer_fewer_new_frontier_edges
                ),
                use_constraint_warnings_in_ordering=(
                    placement_config
                    .use_constraint_warnings_in_ordering
                ),
            )

        current_inventory = (
            inventory.clone()
            if inventory is not None
            else create_default_inventory()
        )

        engine = PatioPlacementEngine(
            patio=patio,
            inventory=current_inventory,
            constraint_engine=(
                constraint_engine
                if constraint_engine is not None
                else create_default_constraint_engine()
            ),
            spiral=spiral,
            config=current_config,
        )

        result = engine.generate()

        attempts.append(
            GenerationAttempt(
                attempt_number=attempt_number,
                seed=seed,
                result=result,
            )
        )

    return tuple(attempts)


# =========================================================
# Convenience factory
# =========================================================

def create_default_placement_engine(
    patio: Patio,
    *,
    seed: Optional[int] = None,
) -> PatioPlacementEngine:
    """Create the recommended default placement engine."""
    return PatioPlacementEngine(
        patio=patio,
        inventory=create_default_inventory(),
        constraint_engine=(
            create_default_constraint_engine()
        ),
        spiral=create_default_spiral(
            patio,
            seed=seed,
        ),
        config=PlacementConfig(
            random_seed=seed,
            maximum_nodes=500_000,
            maximum_seconds=90.0,
            maximum_backtracks=250_000,
            prefer_large_stones=True,
            large_stone_center_weight=2.0,
            stone_size_randomness=0.15,
            orientation_randomness=0.10,
            anchor_randomness=0.08,
            maximum_candidates_per_step=80,
            retain_best_partial=True,
            stop_at_first_complete=True,
            prefer_edge_contact=True,
            prefer_fewer_new_frontier_edges=True,
            use_constraint_warnings_in_ordering=True,
        ),
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    test_patio = Patio(
        width_ft=6.0,
        height_ft=5.0,
    )

    engine = create_default_placement_engine(
        patio=test_patio,
        seed=12345,
    )

    result = engine.generate()

    print("Placement module test")
    print("-" * 55)

    print(
        "Patio:",
        f"{test_patio.width_ft:g}",
        "x",
        f"{test_patio.height_ft:g}",
        "feet",
    )

    print(
        "Complete:",
        result.completed,
    )

    print(
        "Coverage:",
        f"{result.coverage_ratio:.2%}",
    )

    print(
        "Stone count:",
        result.placement_count,
    )

    print(
        "Nodes visited:",
        result.statistics.nodes_visited,
    )

    print(
        "Candidates tested:",
        result.statistics.placements_tested,
    )

    print(
        "Candidates accepted:",
        result.statistics.placements_accepted,
    )

    print(
        "Candidates rejected:",
        result.statistics.placements_rejected,
    )

    print(
        "Backtracks:",
        result.statistics.backtracks,
    )

    print(
        "Elapsed:",
        f"{result.statistics.elapsed_seconds:.3f}",
        "seconds",
    )

    print(
        "Stopped by limit:",
        result.statistics.stopped_by_limit,
    )

    print("\nPlacements")
    print("-" * 55)

    for placement in result.layout.placements:
        print(
            f"ID {placement.placement_id:3d} | "
            f"{placement.stone_name:8s} | "
            f"x={placement.x:2d}, "
            f"y={placement.y:2d} | "
            f"{placement.width_grid}x"
            f"{placement.height_grid} grid | "
            f"rotated={placement.rotated}"
        )

    print("\nResult:")
    print(result.message)
