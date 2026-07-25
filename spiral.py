"""
=========================================================
spiral.py

Project:
    Artistic Patio Generator

Purpose:
    Generate center-out coordinate orders used by the
    stone-placement engine.

Responsibilities:
    - Identify the patio center.
    - Generate rectangular spiral coordinates.
    - Generate center-out distance-ranked coordinates.
    - Account for the width and height of a stone.
    - Provide controlled random variation.
    - Support clockwise and counterclockwise spirals.
    - Produce repeatable results from a random seed.

This module does not place stones or inspect collisions.
Those responsibilities belong to placement.py,
geometry.py, and constraints.py.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from settings import Patio


# =========================================================
# Type aliases
# =========================================================

GridPoint = Tuple[int, int]


# =========================================================
# Enumerations
# =========================================================

class SpiralDirection(str, Enum):
    """Direction in which the spiral turns."""

    CLOCKWISE = "clockwise"
    COUNTERCLOCKWISE = "counterclockwise"


class StartingDirection(str, Enum):
    """Initial direction of the rectangular spiral."""

    RIGHT = "right"
    DOWN = "down"
    LEFT = "left"
    UP = "up"


class SpiralMethod(str, Enum):
    """
    Method used to order candidate positions.

    RECTANGULAR:
        Follows a traditional square or rectangular spiral.

    RADIAL:
        Sorts positions by distance from the patio center.

    HYBRID:
        Combines radial distance with spiral angle. This is
        generally the best choice for artistic placement.
    """

    RECTANGULAR = "rectangular"
    RADIAL = "radial"
    HYBRID = "hybrid"


# =========================================================
# Spiral configuration
# =========================================================

@dataclass(frozen=True)
class SpiralConfig:
    """
    Controls how center-out candidate positions are generated.

    method:
        The coordinate ordering method.

    direction:
        Clockwise or counterclockwise movement.

    starting_direction:
        Direction taken from the center first.

    randomness:
        Amount of controlled variation from 0.0 to 1.0.

        0.0 produces a deterministic order.
        Values around 0.05 to 0.20 usually provide useful
        variation without destroying center-out movement.

    distance_weight:
        Importance of distance from the patio center.

    angle_weight:
        Importance of spiral angular progression.

    edge_penalty:
        Additional penalty for positions near the patio border.

        Larger values keep early stones away from the edge.

    seed:
        Optional random seed for reproducible patterns.
    """

    method: SpiralMethod = SpiralMethod.HYBRID

    direction: SpiralDirection = SpiralDirection.CLOCKWISE

    starting_direction: StartingDirection = StartingDirection.RIGHT

    randomness: float = 0.10

    distance_weight: float = 1.0

    angle_weight: float = 0.12

    edge_penalty: float = 0.10

    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.randomness <= 1.0:
            raise ValueError(
                "Spiral randomness must be between 0.0 and 1.0."
            )

        if self.distance_weight < 0:
            raise ValueError(
                "distance_weight cannot be negative."
            )

        if self.angle_weight < 0:
            raise ValueError(
                "angle_weight cannot be negative."
            )

        if self.edge_penalty < 0:
            raise ValueError(
                "edge_penalty cannot be negative."
            )


# =========================================================
# Spiral generator
# =========================================================

class SpiralGenerator:
    """
    Generates center-out candidate coordinates for a patio.

    Coordinates represent the lower-left or upper-left anchor
    of a stone, depending on the coordinate convention later
    used by placement.py. This module treats coordinate (0, 0)
    as the first grid cell and does not assume a drawing origin.

    A candidate anchor is valid only when the entire stone
    could fit within the patio boundaries.
    """

    def __init__(
        self,
        patio: Patio,
        config: Optional[SpiralConfig] = None,
    ) -> None:
        self.patio = patio
        self.config = config or SpiralConfig()
        self._rng = random.Random(self.config.seed)

    # -----------------------------------------------------
    # Patio properties
    # -----------------------------------------------------

    @property
    def grid_width(self) -> int:
        """Return the patio width in grid cells."""
        return self.patio.width_grid

    @property
    def grid_height(self) -> int:
        """Return the patio height in grid cells."""
        return self.patio.height_grid

    @property
    def patio_center(self) -> Tuple[float, float]:
        """
        Return the geometric center of the patio in grid units.

        The center is expressed as a coordinate between cells.
        """
        return (
            self.grid_width / 2.0,
            self.grid_height / 2.0,
        )

    # -----------------------------------------------------
    # Public coordinate generation
    # -----------------------------------------------------

    def generate(
        self,
        stone_width_grid: int = 1,
        stone_height_grid: int = 1,
    ) -> Tuple[GridPoint, ...]:
        """
        Return all valid stone-anchor positions in center-out order.

        The specified stone dimensions ensure no returned position
        would place the stone outside the patio.

        Example:
            For a 2 x 3-foot stone on a 0.5-foot grid:

                stone_width_grid = 4
                stone_height_grid = 6
        """
        self._validate_stone_dimensions(
            stone_width_grid,
            stone_height_grid,
        )

        if self.config.method == SpiralMethod.RECTANGULAR:
            points = self._rectangular_positions(
                stone_width_grid,
                stone_height_grid,
            )

        elif self.config.method == SpiralMethod.RADIAL:
            points = self._radial_positions(
                stone_width_grid,
                stone_height_grid,
            )

        else:
            points = self._hybrid_positions(
                stone_width_grid,
                stone_height_grid,
            )

        return tuple(points)

    def iter_positions(
        self,
        stone_width_grid: int = 1,
        stone_height_grid: int = 1,
    ) -> Iterator[GridPoint]:
        """Yield valid positions one at a time."""
        yield from self.generate(
            stone_width_grid,
            stone_height_grid,
        )

    def generate_for_orientations(
        self,
        orientations: Iterable[object],
    ) -> dict[Tuple[int, int], Tuple[GridPoint, ...]]:
        """
        Generate candidate positions for multiple orientations.

        Each orientation object must provide:

            width_grid
            height_grid

        This is compatible with inventory.StoneOrientation.

        Returns:
            Dictionary keyed by (width_grid, height_grid).
        """
        result: dict[
            Tuple[int, int],
            Tuple[GridPoint, ...]
        ] = {}

        for orientation in orientations:
            width = int(getattr(orientation, "width_grid"))
            height = int(getattr(orientation, "height_grid"))
            key = (width, height)

            if key not in result:
                result[key] = self.generate(width, height)

        return result

    # -----------------------------------------------------
    # Rectangular spiral
    # -----------------------------------------------------

    def _rectangular_positions(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> List[GridPoint]:
        """
        Generate a traditional rectangular spiral.

        The raw spiral is centered on the best anchor position for
        the stone, then clipped to valid patio anchor coordinates.
        """
        max_x = self.grid_width - stone_width_grid
        max_y = self.grid_height - stone_height_grid

        center_x, center_y = self._ideal_anchor_center(
            stone_width_grid,
            stone_height_grid,
        )

        start_x = min(max(round(center_x), 0), max_x)
        start_y = min(max(round(center_y), 0), max_y)

        directions = self._direction_vectors()

        visited = set()
        points: List[GridPoint] = []

        x = start_x
        y = start_y

        if self._anchor_is_valid(
            x,
            y,
            stone_width_grid,
            stone_height_grid,
        ):
            points.append((x, y))
            visited.add((x, y))

        total_positions = (max_x + 1) * (max_y + 1)

        step_length = 1
        direction_index = 0

        while len(points) < total_positions:
            for _ in range(2):
                dx, dy = directions[direction_index % 4]

                for _ in range(step_length):
                    x += dx
                    y += dy

                    point = (x, y)

                    if (
                        point not in visited
                        and self._anchor_is_valid(
                            x,
                            y,
                            stone_width_grid,
                            stone_height_grid,
                        )
                    ):
                        visited.add(point)
                        points.append(point)

                direction_index += 1

            step_length += 1

            # Defensive stop for malformed dimensions.
            if step_length > (
                self.grid_width
                + self.grid_height
                + max(self.grid_width, self.grid_height)
            ):
                break

        # A rectangular spiral can skip coordinates when the start
        # lies near a clipped boundary. Append any missing positions
        # using radial center-out order.
        if len(points) < total_positions:
            for point in self._radial_positions(
                stone_width_grid,
                stone_height_grid,
            ):
                if point not in visited:
                    visited.add(point)
                    points.append(point)

        return self._apply_controlled_variation(points)

    # -----------------------------------------------------
    # Radial ordering
    # -----------------------------------------------------

    def _radial_positions(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> List[GridPoint]:
        """
        Sort anchor positions by the center of each stone's distance
        from the patio center.
        """
        candidates = self._all_valid_anchors(
            stone_width_grid,
            stone_height_grid,
        )

        scored = [
            (
                self._radial_score(
                    x,
                    y,
                    stone_width_grid,
                    stone_height_grid,
                ),
                x,
                y,
            )
            for x, y in candidates
        ]

        scored.sort(key=lambda item: item[0])

        points = [
            (x, y)
            for _, x, y in scored
        ]

        return self._apply_controlled_variation(points)

    # -----------------------------------------------------
    # Hybrid artistic spiral
    # -----------------------------------------------------

    def _hybrid_positions(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> List[GridPoint]:
        """
        Combine center distance, spiral angle, and border preference.

        This ordering produces a stronger flowing-outward appearance
        than a pure rectangular spiral while still placing central
        positions first.
        """
        candidates = self._all_valid_anchors(
            stone_width_grid,
            stone_height_grid,
        )

        scored = []

        for x, y in candidates:
            radial_distance = self._stone_center_distance(
                x,
                y,
                stone_width_grid,
                stone_height_grid,
            )

            angle = self._normalized_spiral_angle(
                x,
                y,
                stone_width_grid,
                stone_height_grid,
            )

            border_cost = self._border_cost(
                x,
                y,
                stone_width_grid,
                stone_height_grid,
            )

            random_cost = self._rng.uniform(
                -self.config.randomness,
                self.config.randomness,
            )

            score = (
                radial_distance * self.config.distance_weight
                + angle * self.config.angle_weight
                + border_cost * self.config.edge_penalty
                + random_cost
            )

            scored.append((score, x, y))

        scored.sort(key=lambda item: item[0])

        return [
            (x, y)
            for _, x, y in scored
        ]

    # -----------------------------------------------------
    # Scoring helpers
    # -----------------------------------------------------

    def _radial_score(
        self,
        x: int,
        y: int,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> float:
        """Calculate center-out radial ordering score."""
        distance = self._stone_center_distance(
            x,
            y,
            stone_width_grid,
            stone_height_grid,
        )

        border_cost = self._border_cost(
            x,
            y,
            stone_width_grid,
            stone_height_grid,
        )

        random_cost = self._rng.uniform(
            -self.config.randomness,
            self.config.randomness,
        )

        return (
            distance * self.config.distance_weight
            + border_cost * self.config.edge_penalty
            + random_cost
        )

    def _stone_center_distance(
        self,
        x: int,
        y: int,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> float:
        """
        Return distance between the placed stone's center and the
        patio's geometric center.
        """
        patio_cx, patio_cy = self.patio_center

        stone_cx = x + stone_width_grid / 2.0
        stone_cy = y + stone_height_grid / 2.0

        return math.hypot(
            stone_cx - patio_cx,
            stone_cy - patio_cy,
        )

    def _normalized_spiral_angle(
        self,
        x: int,
        y: int,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> float:
        """
        Return an angle value normalized to the selected spiral
        direction and starting direction.
        """
        patio_cx, patio_cy = self.patio_center

        stone_cx = x + stone_width_grid / 2.0
        stone_cy = y + stone_height_grid / 2.0

        dx = stone_cx - patio_cx
        dy = stone_cy - patio_cy

        angle = math.atan2(dy, dx)

        starting_offset = {
            StartingDirection.RIGHT: 0.0,
            StartingDirection.DOWN: math.pi / 2.0,
            StartingDirection.LEFT: math.pi,
            StartingDirection.UP: 3.0 * math.pi / 2.0,
        }[self.config.starting_direction]

        angle -= starting_offset

        if self.config.direction == SpiralDirection.COUNTERCLOCKWISE:
            angle = -angle

        return angle % (2.0 * math.pi)

    def _border_cost(
        self,
        x: int,
        y: int,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> float:
        """
        Calculate a border-proximity cost.

        A larger value means the stone lies closer to a patio edge.
        This helps reserve border positions for later in the
        center-out process.
        """
        left_gap = x
        top_gap = y
        right_gap = self.grid_width - (x + stone_width_grid)
        bottom_gap = self.grid_height - (y + stone_height_grid)

        nearest_edge = min(
            left_gap,
            top_gap,
            right_gap,
            bottom_gap,
        )

        max_possible_gap = max(
            min(self.grid_width, self.grid_height) / 2.0,
            1.0,
        )

        normalized_gap = nearest_edge / max_possible_gap

        return max(0.0, 1.0 - normalized_gap)

    # -----------------------------------------------------
    # Controlled variation
    # -----------------------------------------------------

    def _apply_controlled_variation(
        self,
        points: Sequence[GridPoint],
    ) -> List[GridPoint]:
        """
        Add limited randomness while preserving center-out grouping.

        Positions are divided into small local groups. Each group may
        be shuffled, but distant outer positions cannot jump ahead of
        much more central positions.
        """
        result = list(points)

        if self.config.randomness <= 0.0 or len(result) < 2:
            return result

        max_window = max(
            2,
            round(2 + self.config.randomness * 18),
        )

        varied: List[GridPoint] = []

        index = 0

        while index < len(result):
            window_size = self._rng.randint(2, max_window)
            group = result[index:index + window_size]

            self._rng.shuffle(group)
            varied.extend(group)

            index += window_size

        return varied

    # -----------------------------------------------------
    # Direction helpers
    # -----------------------------------------------------

    def _direction_vectors(self) -> Tuple[GridPoint, ...]:
        """
        Return spiral direction vectors in the requested order.

        Grid vectors:
            right = (1, 0)
            down  = (0, 1)
            left  = (-1, 0)
            up    = (0, -1)
        """
        clockwise = {
            StartingDirection.RIGHT: (
                (1, 0),
                (0, 1),
                (-1, 0),
                (0, -1),
            ),
            StartingDirection.DOWN: (
                (0, 1),
                (-1, 0),
                (0, -1),
                (1, 0),
            ),
            StartingDirection.LEFT: (
                (-1, 0),
                (0, -1),
                (1, 0),
                (0, 1),
            ),
            StartingDirection.UP: (
                (0, -1),
                (1, 0),
                (0, 1),
                (-1, 0),
            ),
        }

        counterclockwise = {
            StartingDirection.RIGHT: (
                (1, 0),
                (0, -1),
                (-1, 0),
                (0, 1),
            ),
            StartingDirection.UP: (
                (0, -1),
                (-1, 0),
                (0, 1),
                (1, 0),
            ),
            StartingDirection.LEFT: (
                (-1, 0),
                (0, 1),
                (1, 0),
                (0, -1),
            ),
            StartingDirection.DOWN: (
                (0, 1),
                (1, 0),
                (0, -1),
                (-1, 0),
            ),
        }

        if self.config.direction == SpiralDirection.CLOCKWISE:
            return clockwise[self.config.starting_direction]

        return counterclockwise[self.config.starting_direction]

    # -----------------------------------------------------
    # Anchor generation
    # -----------------------------------------------------

    def _all_valid_anchors(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> List[GridPoint]:
        """Return every anchor at which the stone fits in the patio."""
        max_x = self.grid_width - stone_width_grid
        max_y = self.grid_height - stone_height_grid

        return [
            (x, y)
            for y in range(max_y + 1)
            for x in range(max_x + 1)
        ]

    def _ideal_anchor_center(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> Tuple[float, float]:
        """
        Return the anchor coordinate that would place the stone's
        center at the exact patio center.
        """
        patio_cx, patio_cy = self.patio_center

        return (
            patio_cx - stone_width_grid / 2.0,
            patio_cy - stone_height_grid / 2.0,
        )

    def _anchor_is_valid(
        self,
        x: int,
        y: int,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> bool:
        """Return whether the complete stone stays within the patio."""
        return (
            x >= 0
            and y >= 0
            and x + stone_width_grid <= self.grid_width
            and y + stone_height_grid <= self.grid_height
        )

    # -----------------------------------------------------
    # Validation
    # -----------------------------------------------------

    def _validate_stone_dimensions(
        self,
        stone_width_grid: int,
        stone_height_grid: int,
    ) -> None:
        """Validate stone dimensions for this patio."""
        for value, label in (
            (stone_width_grid, "stone_width_grid"),
            (stone_height_grid, "stone_height_grid"),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{label} must be an integer."
                )

            if value <= 0:
                raise ValueError(
                    f"{label} must be greater than zero."
                )

        if stone_width_grid > self.grid_width:
            raise ValueError(
                "The stone width exceeds the patio width."
            )

        if stone_height_grid > self.grid_height:
            raise ValueError(
                "The stone height exceeds the patio height."
            )


# =========================================================
# Convenience functions
# =========================================================

def create_default_spiral(
    patio: Patio,
    *,
    seed: Optional[int] = None,
) -> SpiralGenerator:
    """
    Create the recommended artistic spiral generator.

    The hybrid method emphasizes:
        - large stones near the center,
        - outward movement,
        - controlled variation,
        - reduced early border placement.
    """
    config = SpiralConfig(
        method=SpiralMethod.HYBRID,
        direction=SpiralDirection.CLOCKWISE,
        starting_direction=StartingDirection.RIGHT,
        randomness=0.10,
        distance_weight=1.0,
        angle_weight=0.12,
        edge_penalty=0.10,
        seed=seed,
    )

    return SpiralGenerator(
        patio=patio,
        config=config,
    )


def alternate_spiral_config(
    pattern_number: int,
    *,
    base_seed: Optional[int] = None,
) -> SpiralConfig:
    """
    Create controlled variations for different patio patterns.

    This helps the optimizer produce twenty distinct layouts while
    retaining the center-out artistic design philosophy.
    """
    if pattern_number < 1:
        raise ValueError(
            "pattern_number must be at least 1."
        )

    directions = (
        SpiralDirection.CLOCKWISE,
        SpiralDirection.COUNTERCLOCKWISE,
    )

    starting_directions = (
        StartingDirection.RIGHT,
        StartingDirection.DOWN,
        StartingDirection.LEFT,
        StartingDirection.UP,
    )

    methods = (
        SpiralMethod.HYBRID,
        SpiralMethod.HYBRID,
        SpiralMethod.HYBRID,
        SpiralMethod.RADIAL,
        SpiralMethod.RECTANGULAR,
    )

    seed = (
        None
        if base_seed is None
        else base_seed + pattern_number
    )

    return SpiralConfig(
        method=methods[(pattern_number - 1) % len(methods)],
        direction=directions[
            (pattern_number - 1) % len(directions)
        ],
        starting_direction=starting_directions[
            (pattern_number - 1) % len(starting_directions)
        ],
        randomness=0.06 + 0.01 * ((pattern_number - 1) % 10),
        distance_weight=1.0,
        angle_weight=0.08 + 0.02 * ((pattern_number - 1) % 5),
        edge_penalty=0.08 + 0.01 * ((pattern_number - 1) % 4),
        seed=seed,
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    # Avoid importing a module-level PATIO from settings.py.
    # Patio input should ultimately occur in main.py.
    test_patio = Patio(
        width_ft=12.0,
        height_ft=10.0,
    )

    config = SpiralConfig(
        method=SpiralMethod.HYBRID,
        direction=SpiralDirection.CLOCKWISE,
        starting_direction=StartingDirection.RIGHT,
        randomness=0.10,
        seed=42,
    )

    generator = SpiralGenerator(
        patio=test_patio,
        config=config,
    )

    # A 2 x 3-foot stone is 4 x 6 half-foot grid cells.
    positions = generator.generate(
        stone_width_grid=4,
        stone_height_grid=6,
    )

    print("Patio grid:")
    print(
        f"{test_patio.width_grid} x "
        f"{test_patio.height_grid}"
    )

    print("\nPatio center:")
    print(generator.patio_center)

    print("\nFirst 25 candidate positions for a 2x3 stone:")

    for index, point in enumerate(
        positions[:25],
        start=1,
    ):
        print(
            f"{index:2d}. x={point[0]:2d}, y={point[1]:2d}"
        )

    print("\nTotal valid anchor positions:")
    print(len(positions))

    print("\nPattern configuration examples:")

    for pattern_number in range(1, 6):
        pattern_config = alternate_spiral_config(
            pattern_number,
            base_seed=1000,
        )

        print(
            f"Pattern {pattern_number}: "
            f"{pattern_config.method.value}, "
            f"{pattern_config.direction.value}, "
            f"start={pattern_config.starting_direction.value}, "
            f"randomness={pattern_config.randomness:.2f}, "
            f"seed={pattern_config.seed}"
        )
