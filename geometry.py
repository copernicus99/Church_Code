"""
=========================================================
geometry.py

Project:
    Artistic Patio Generator

Purpose:
    Provide shared geometric data structures and operations
    for patio stones and patio layouts.

Responsibilities:
    - Represent grid points, edges, rectangles, and placements.
    - Convert between feet and half-foot grid units.
    - Detect overlap and edge adjacency.
    - Measure shared edges.
    - Identify corners and corner meetings.
    - Calculate distances and center positions.
    - Detect seams and collinear edges.
    - Validate that placements remain inside the patio.
    - Produce occupied grid cells and boundary segments.

Coordinate convention:
    - The patio origin is (0, 0).
    - x increases from left to right.
    - y increases from top to bottom in the logical board.
    - Rectangle coordinates refer to the upper-left corner.
    - Right and bottom boundaries are exclusive.

Example:
    Rectangle(x=2, y=3, width=4, height=6)

    occupies:
        x = 2, 3, 4, 5
        y = 3, 4, 5, 6, 7, 8

    boundaries:
        left   = 2
        right  = 6
        top    = 3
        bottom = 9

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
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

from settings import GRID_SIZE, Patio


# =========================================================
# Type aliases
# =========================================================

GridCoordinate = int
GridDimensions = Tuple[int, int]
FeetDimensions = Tuple[float, float]


# =========================================================
# Exceptions
# =========================================================

class GeometryError(Exception):
    """Base exception for geometry-related errors."""


class InvalidDimensionError(GeometryError):
    """Raised when a width or height is invalid."""


class InvalidCoordinateError(GeometryError):
    """Raised when a coordinate is invalid."""


class GridConversionError(GeometryError):
    """Raised when a feet value cannot be represented on the grid."""


# =========================================================
# Directions
# =========================================================

class Side(str, Enum):
    """The four sides of an axis-aligned rectangle."""

    TOP = "top"
    RIGHT = "right"
    BOTTOM = "bottom"
    LEFT = "left"

    @property
    def opposite(self) -> Side:
        """Return the opposite side."""
        return {
            Side.TOP: Side.BOTTOM,
            Side.RIGHT: Side.LEFT,
            Side.BOTTOM: Side.TOP,
            Side.LEFT: Side.RIGHT,
        }[self]


class Orientation(str, Enum):
    """Orientation of an edge or seam."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class CornerName(str, Enum):
    """Names of rectangle corners."""

    TOP_LEFT = "top_left"
    TOP_RIGHT = "top_right"
    BOTTOM_RIGHT = "bottom_right"
    BOTTOM_LEFT = "bottom_left"


# =========================================================
# Point
# =========================================================

@dataclass(frozen=True, order=True)
class GridPoint:
    """A point expressed in integer grid coordinates."""

    x: int
    y: int

    def __post_init__(self) -> None:
        validate_integer(self.x, "x")
        validate_integer(self.y, "y")

    def translated(self, dx: int = 0, dy: int = 0) -> GridPoint:
        """Return a translated copy of this point."""
        validate_integer(dx, "dx")
        validate_integer(dy, "dy")

        return GridPoint(
            x=self.x + dx,
            y=self.y + dy,
        )

    def distance_to(self, other: GridPoint) -> float:
        """Return Euclidean distance to another grid point."""
        return math.hypot(
            self.x - other.x,
            self.y - other.y,
        )

    def manhattan_distance_to(self, other: GridPoint) -> int:
        """Return Manhattan distance to another grid point."""
        return (
            abs(self.x - other.x)
            + abs(self.y - other.y)
        )

    def to_feet(self) -> Tuple[float, float]:
        """Return this coordinate in feet."""
        return (
            grid_to_feet(self.x),
            grid_to_feet(self.y),
        )


# =========================================================
# Edge
# =========================================================

@dataclass(frozen=True)
class Edge:
    """
    An axis-aligned line segment between two grid points.

    Endpoints are normalized automatically so that:

        horizontal edges run left to right;
        vertical edges run top to bottom.
    """

    start: GridPoint
    end: GridPoint

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise GeometryError(
                "An edge must have nonzero length."
            )

        if (
            self.start.x != self.end.x
            and self.start.y != self.end.y
        ):
            raise GeometryError(
                "Only horizontal or vertical edges are supported."
            )

        normalized_start, normalized_end = normalize_edge_points(
            self.start,
            self.end,
        )

        object.__setattr__(self, "start", normalized_start)
        object.__setattr__(self, "end", normalized_end)

    @property
    def orientation(self) -> Orientation:
        """Return horizontal or vertical orientation."""
        if self.start.y == self.end.y:
            return Orientation.HORIZONTAL

        return Orientation.VERTICAL

    @property
    def length_grid(self) -> int:
        """Return edge length in grid units."""
        return (
            abs(self.end.x - self.start.x)
            + abs(self.end.y - self.start.y)
        )

    @property
    def length_ft(self) -> float:
        """Return edge length in feet."""
        return grid_to_feet(self.length_grid)

    @property
    def fixed_coordinate(self) -> int:
        """
        Return the coordinate that remains fixed along the edge.

        Horizontal:
            y coordinate

        Vertical:
            x coordinate
        """
        if self.orientation == Orientation.HORIZONTAL:
            return self.start.y

        return self.start.x

    @property
    def interval(self) -> Tuple[int, int]:
        """
        Return the variable-coordinate interval.

        Horizontal:
            x interval

        Vertical:
            y interval
        """
        if self.orientation == Orientation.HORIZONTAL:
            return self.start.x, self.end.x

        return self.start.y, self.end.y

    def contains_point(
        self,
        point: GridPoint,
        *,
        include_endpoints: bool = True,
    ) -> bool:
        """Return whether a point lies on this edge."""
        if self.orientation == Orientation.HORIZONTAL:
            if point.y != self.start.y:
                return False

            low, high = self.start.x, self.end.x
            value = point.x

        else:
            if point.x != self.start.x:
                return False

            low, high = self.start.y, self.end.y
            value = point.y

        if include_endpoints:
            return low <= value <= high

        return low < value < high

    def is_collinear_with(self, other: Edge) -> bool:
        """Return whether two edges lie on the same infinite line."""
        return (
            self.orientation == other.orientation
            and self.fixed_coordinate == other.fixed_coordinate
        )

    def overlap_length_grid(self, other: Edge) -> int:
        """
        Return the positive shared collinear length.

        Returns zero when the edges are not collinear or only meet
        at a single endpoint.
        """
        if not self.is_collinear_with(other):
            return 0

        a_start, a_end = self.interval
        b_start, b_end = other.interval

        return max(
            0,
            min(a_end, b_end) - max(a_start, b_start),
        )

    def overlaps(self, other: Edge) -> bool:
        """Return whether two edges share positive line length."""
        return self.overlap_length_grid(other) > 0

    def intersection_point(
        self,
        other: Edge,
    ) -> Optional[GridPoint]:
        """
        Return a single intersection point, when applicable.

        Collinear overlapping edges do not have one unique
        intersection point and therefore return None.
        """
        if self.orientation == other.orientation:
            if not self.is_collinear_with(other):
                return None

            if self.overlap_length_grid(other) > 0:
                return None

            common_points = {
                self.start,
                self.end,
            }.intersection(
                {
                    other.start,
                    other.end,
                }
            )

            if len(common_points) == 1:
                return next(iter(common_points))

            return None

        horizontal = (
            self
            if self.orientation == Orientation.HORIZONTAL
            else other
        )

        vertical = (
            self
            if self.orientation == Orientation.VERTICAL
            else other
        )

        point = GridPoint(
            x=vertical.start.x,
            y=horizontal.start.y,
        )

        if (
            horizontal.contains_point(point)
            and vertical.contains_point(point)
        ):
            return point

        return None

    def unit_segments(self) -> Tuple[Edge, ...]:
        """
        Split the edge into one-grid-unit segments.

        These are useful for seam maps and shared-boundary counting.
        """
        segments: List[Edge] = []

        if self.orientation == Orientation.HORIZONTAL:
            for x in range(self.start.x, self.end.x):
                segments.append(
                    Edge(
                        GridPoint(x, self.start.y),
                        GridPoint(x + 1, self.start.y),
                    )
                )

        else:
            for y in range(self.start.y, self.end.y):
                segments.append(
                    Edge(
                        GridPoint(self.start.x, y),
                        GridPoint(self.start.x, y + 1),
                    )
                )

        return tuple(segments)


# =========================================================
# Rectangle
# =========================================================

@dataclass(frozen=True)
class GridRectangle:
    """
    An axis-aligned rectangle in integer grid units.

    x and y identify its upper-left anchor.
    """

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        validate_integer(self.x, "x")
        validate_integer(self.y, "y")
        validate_positive_integer(self.width, "width")
        validate_positive_integer(self.height, "height")

    @property
    def left(self) -> int:
        return self.x

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def top(self) -> int:
        return self.y

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def area_grid(self) -> int:
        """Return area in grid cells."""
        return self.width * self.height

    @property
    def area_sq_ft(self) -> float:
        """Return area in square feet."""
        return (
            grid_to_feet(self.width)
            * grid_to_feet(self.height)
        )

    @property
    def dimensions_grid(self) -> GridDimensions:
        return self.width, self.height

    @property
    def dimensions_ft(self) -> FeetDimensions:
        return (
            grid_to_feet(self.width),
            grid_to_feet(self.height),
        )

    @property
    def center(self) -> Tuple[float, float]:
        """Return the rectangle center in grid coordinates."""
        return (
            self.x + self.width / 2.0,
            self.y + self.height / 2.0,
        )

    @property
    def center_ft(self) -> Tuple[float, float]:
        """Return the rectangle center in feet."""
        cx, cy = self.center

        return (
            grid_to_feet(cx),
            grid_to_feet(cy),
        )

    @property
    def top_left(self) -> GridPoint:
        return GridPoint(self.left, self.top)

    @property
    def top_right(self) -> GridPoint:
        return GridPoint(self.right, self.top)

    @property
    def bottom_right(self) -> GridPoint:
        return GridPoint(self.right, self.bottom)

    @property
    def bottom_left(self) -> GridPoint:
        return GridPoint(self.left, self.bottom)

    @property
    def corners(self) -> Tuple[GridPoint, ...]:
        """Return corners in clockwise order."""
        return (
            self.top_left,
            self.top_right,
            self.bottom_right,
            self.bottom_left,
        )

    @property
    def named_corners(self) -> Dict[CornerName, GridPoint]:
        return {
            CornerName.TOP_LEFT: self.top_left,
            CornerName.TOP_RIGHT: self.top_right,
            CornerName.BOTTOM_RIGHT: self.bottom_right,
            CornerName.BOTTOM_LEFT: self.bottom_left,
        }

    @property
    def edges(self) -> Dict[Side, Edge]:
        """Return all four boundary edges."""
        return {
            Side.TOP: Edge(
                self.top_left,
                self.top_right,
            ),
            Side.RIGHT: Edge(
                self.top_right,
                self.bottom_right,
            ),
            Side.BOTTOM: Edge(
                self.bottom_left,
                self.bottom_right,
            ),
            Side.LEFT: Edge(
                self.top_left,
                self.bottom_left,
            ),
        }

    def edge(self, side: Side) -> Edge:
        """Return one rectangle edge."""
        return self.edges[side]

    def translated(
        self,
        dx: int = 0,
        dy: int = 0,
    ) -> GridRectangle:
        """Return a translated rectangle."""
        validate_integer(dx, "dx")
        validate_integer(dy, "dy")

        return GridRectangle(
            x=self.x + dx,
            y=self.y + dy,
            width=self.width,
            height=self.height,
        )

    def rotated(self) -> GridRectangle:
        """
        Return a 90-degree rotated rectangle at the same anchor.

        This swaps width and height but does not rotate around
        the rectangle's center.
        """
        return GridRectangle(
            x=self.x,
            y=self.y,
            width=self.height,
            height=self.width,
        )

    def contains_point(
        self,
        point: GridPoint,
        *,
        include_boundary: bool = True,
    ) -> bool:
        """Return whether a point lies inside the rectangle."""
        if include_boundary:
            return (
                self.left <= point.x <= self.right
                and self.top <= point.y <= self.bottom
            )

        return (
            self.left < point.x < self.right
            and self.top < point.y < self.bottom
        )

    def contains_cell(self, x: int, y: int) -> bool:
        """Return whether a unit grid cell is occupied."""
        return (
            self.left <= x < self.right
            and self.top <= y < self.bottom
        )

    def contains_rectangle(
        self,
        other: GridRectangle,
    ) -> bool:
        """Return whether another rectangle is fully contained."""
        return (
            self.left <= other.left
            and self.top <= other.top
            and self.right >= other.right
            and self.bottom >= other.bottom
        )

    def overlaps(
        self,
        other: GridRectangle,
    ) -> bool:
        """
        Return whether rectangle interiors overlap.

        Merely touching along an edge or corner is not overlap.
        """
        return (
            self.left < other.right
            and self.right > other.left
            and self.top < other.bottom
            and self.bottom > other.top
        )

    def intersection(
        self,
        other: GridRectangle,
    ) -> Optional[GridRectangle]:
        """Return the interior intersection rectangle."""
        left = max(self.left, other.left)
        right = min(self.right, other.right)
        top = max(self.top, other.top)
        bottom = min(self.bottom, other.bottom)

        if left >= right or top >= bottom:
            return None

        return GridRectangle(
            x=left,
            y=top,
            width=right - left,
            height=bottom - top,
        )

    def intersection_area_grid(
        self,
        other: GridRectangle,
    ) -> int:
        """Return overlap area in grid cells."""
        intersection = self.intersection(other)

        return 0 if intersection is None else intersection.area_grid

    def shares_edge_with(
        self,
        other: GridRectangle,
    ) -> bool:
        """Return whether rectangles share positive edge length."""
        return self.shared_edge_length_grid(other) > 0

    def shared_edge_length_grid(
        self,
        other: GridRectangle,
    ) -> int:
        """Return total shared boundary length in grid units."""
        total = 0

        for edge_a in self.edges.values():
            for edge_b in other.edges.values():
                total += edge_a.overlap_length_grid(edge_b)

        return total

    def shared_edge_length_ft(
        self,
        other: GridRectangle,
    ) -> float:
        """Return total shared boundary length in feet."""
        return grid_to_feet(
            self.shared_edge_length_grid(other)
        )

    def shared_sides(
        self,
        other: GridRectangle,
    ) -> Tuple[Tuple[Side, Side, int], ...]:
        """
        Return pairs of touching sides and overlap lengths.

        Each result is:

            (this_rectangle_side, other_rectangle_side, length_grid)
        """
        results: List[Tuple[Side, Side, int]] = []

        for side_a, edge_a in self.edges.items():
            for side_b, edge_b in other.edges.items():
                overlap = edge_a.overlap_length_grid(edge_b)

                if overlap > 0:
                    results.append(
                        (side_a, side_b, overlap)
                    )

        return tuple(results)

    def touches_at_corner(
        self,
        other: GridRectangle,
    ) -> bool:
        """
        Return whether the rectangles touch only at one or more
        corner points, without sharing an edge or overlapping.
        """
        if self.overlaps(other) or self.shares_edge_with(other):
            return False

        return bool(
            set(self.corners).intersection(other.corners)
        )

    def touching_corner_points(
        self,
        other: GridRectangle,
    ) -> Tuple[GridPoint, ...]:
        """Return shared corner points."""
        if self.overlaps(other):
            return ()

        return tuple(
            sorted(
                set(self.corners).intersection(other.corners)
            )
        )

    def distance_to_center(
        self,
        center_x: float,
        center_y: float,
    ) -> float:
        """Return distance from rectangle center to a target point."""
        cx, cy = self.center

        return math.hypot(
            cx - center_x,
            cy - center_y,
        )

    def distance_to_rectangle(
        self,
        other: GridRectangle,
    ) -> float:
        """
        Return minimum distance between rectangle boundaries.

        Overlapping or touching rectangles return zero.
        """
        horizontal_gap = max(
            other.left - self.right,
            self.left - other.right,
            0,
        )

        vertical_gap = max(
            other.top - self.bottom,
            self.top - other.bottom,
            0,
        )

        return math.hypot(
            horizontal_gap,
            vertical_gap,
        )

    def occupied_cells(self) -> Iterator[GridPoint]:
        """Yield every grid cell occupied by the rectangle."""
        for y in range(self.top, self.bottom):
            for x in range(self.left, self.right):
                yield GridPoint(x, y)

    def occupied_cell_set(self) -> Set[GridPoint]:
        """Return all occupied grid cells as a set."""
        return set(self.occupied_cells())

    def boundary_unit_segments(self) -> Tuple[Edge, ...]:
        """Return all one-unit segments forming the boundary."""
        segments: List[Edge] = []

        for edge in self.edges.values():
            segments.extend(edge.unit_segments())

        return tuple(segments)

    def perimeter_grid(self) -> int:
        """Return perimeter in grid units."""
        return 2 * (self.width + self.height)

    def perimeter_ft(self) -> float:
        """Return perimeter in feet."""
        return grid_to_feet(self.perimeter_grid())


# =========================================================
# Stone placement
# =========================================================

@dataclass(frozen=True)
class StonePlacement:
    """
    Geometric placement of one stone in a patio pattern.

    placement_id must uniquely identify the physical stone.
    stone_name identifies its size/type.
    """

    placement_id: int
    stone_name: str
    rectangle: GridRectangle
    rotated: bool = False

    def __post_init__(self) -> None:
        validate_positive_integer(
            self.placement_id,
            "placement_id",
        )

        if not self.stone_name.strip():
            raise ValueError(
                "stone_name cannot be empty."
            )

    @property
    def x(self) -> int:
        return self.rectangle.x

    @property
    def y(self) -> int:
        return self.rectangle.y

    @property
    def width_grid(self) -> int:
        return self.rectangle.width

    @property
    def height_grid(self) -> int:
        return self.rectangle.height

    @property
    def width_ft(self) -> float:
        return grid_to_feet(self.width_grid)

    @property
    def height_ft(self) -> float:
        return grid_to_feet(self.height_grid)

    @property
    def area_sq_ft(self) -> float:
        return self.rectangle.area_sq_ft

    @property
    def center(self) -> Tuple[float, float]:
        return self.rectangle.center

    def overlaps(self, other: StonePlacement) -> bool:
        return self.rectangle.overlaps(other.rectangle)

    def shares_edge_with(
        self,
        other: StonePlacement,
    ) -> bool:
        return self.rectangle.shares_edge_with(
            other.rectangle
        )

    def shared_edge_length_grid(
        self,
        other: StonePlacement,
    ) -> int:
        return self.rectangle.shared_edge_length_grid(
            other.rectangle
        )

    def is_same_size_type(
        self,
        other: StonePlacement,
    ) -> bool:
        """
        Return whether both placements have the same stone name.

        The canonical stone name should remain the same after
        rotation. For example, both 2x3 and rotated 3x2 placements
        should have stone_name='2x3'.
        """
        return self.stone_name == other.stone_name


# =========================================================
# Patio boundary helpers
# =========================================================

def patio_rectangle(patio: Patio) -> GridRectangle:
    """Return the complete patio as a grid rectangle."""
    return GridRectangle(
        x=0,
        y=0,
        width=patio.width_grid,
        height=patio.height_grid,
    )


def fits_inside_patio(
    rectangle: GridRectangle,
    patio: Patio,
) -> bool:
    """Return whether a rectangle fits fully inside the patio."""
    return patio_rectangle(patio).contains_rectangle(rectangle)


def touches_patio_border(
    rectangle: GridRectangle,
    patio: Patio,
) -> bool:
    """Return whether any rectangle side touches the patio border."""
    boundary = patio_rectangle(patio)

    return (
        rectangle.left == boundary.left
        or rectangle.right == boundary.right
        or rectangle.top == boundary.top
        or rectangle.bottom == boundary.bottom
    )


def patio_border_sides_touched(
    rectangle: GridRectangle,
    patio: Patio,
) -> Tuple[Side, ...]:
    """Return each patio border touched by a rectangle."""
    boundary = patio_rectangle(patio)
    sides: List[Side] = []

    if rectangle.top == boundary.top:
        sides.append(Side.TOP)

    if rectangle.right == boundary.right:
        sides.append(Side.RIGHT)

    if rectangle.bottom == boundary.bottom:
        sides.append(Side.BOTTOM)

    if rectangle.left == boundary.left:
        sides.append(Side.LEFT)

    return tuple(sides)


def border_contact_length_grid(
    rectangle: GridRectangle,
    patio: Patio,
) -> int:
    """Return rectangle boundary length touching the patio border."""
    boundary = patio_rectangle(patio)
    total = 0

    if rectangle.top == boundary.top:
        total += rectangle.width

    if rectangle.bottom == boundary.bottom:
        total += rectangle.width

    if rectangle.left == boundary.left:
        total += rectangle.height

    if rectangle.right == boundary.right:
        total += rectangle.height

    return total


def distance_to_nearest_patio_border_grid(
    rectangle: GridRectangle,
    patio: Patio,
) -> int:
    """
    Return the smallest gap between a rectangle and any patio edge.
    """
    boundary = patio_rectangle(patio)

    return min(
        rectangle.left - boundary.left,
        boundary.right - rectangle.right,
        rectangle.top - boundary.top,
        boundary.bottom - rectangle.bottom,
    )


# =========================================================
# Placement collection functions
# =========================================================

def any_overlaps(
    placements: Sequence[StonePlacement],
) -> bool:
    """Return whether any two placements overlap."""
    for index, first in enumerate(placements):
        for second in placements[index + 1:]:
            if first.overlaps(second):
                return True

    return False


def overlapping_pairs(
    placements: Sequence[StonePlacement],
) -> Tuple[Tuple[StonePlacement, StonePlacement], ...]:
    """Return all overlapping placement pairs."""
    pairs: List[
        Tuple[StonePlacement, StonePlacement]
    ] = []

    for index, first in enumerate(placements):
        for second in placements[index + 1:]:
            if first.overlaps(second):
                pairs.append((first, second))

    return tuple(pairs)


def edge_adjacent_pairs(
    placements: Sequence[StonePlacement],
) -> Tuple[
    Tuple[StonePlacement, StonePlacement, int],
    ...
]:
    """
    Return all edge-adjacent pairs and their shared lengths.
    """
    pairs: List[
        Tuple[StonePlacement, StonePlacement, int]
    ] = []

    for index, first in enumerate(placements):
        for second in placements[index + 1:]:
            shared_length = first.shared_edge_length_grid(second)

            if shared_length > 0:
                pairs.append(
                    (
                        first,
                        second,
                        shared_length,
                    )
                )

    return tuple(pairs)


def same_type_edge_adjacent_pairs(
    placements: Sequence[StonePlacement],
) -> Tuple[
    Tuple[StonePlacement, StonePlacement, int],
    ...
]:
    """
    Return same-size stone pairs that share an edge.

    constraints.py may use this to enforce or penalize
    identical-size adjacency.
    """
    return tuple(
        (first, second, length)
        for first, second, length in edge_adjacent_pairs(placements)
        if first.is_same_size_type(second)
    )


def placements_at_corner(
    placements: Iterable[StonePlacement],
    corner: GridPoint,
) -> Tuple[StonePlacement, ...]:
    """Return placements having the specified corner."""
    return tuple(
        placement
        for placement in placements
        if corner in placement.rectangle.corners
    )


def corner_meeting_map(
    placements: Iterable[StonePlacement],
) -> Dict[GridPoint, Tuple[StonePlacement, ...]]:
    """
    Map each geometric corner to the placements meeting there.

    This function counts stone corners only. The stricter
    four-corners rule may also need to inspect the four quadrants
    around each point, which is provided by quadrant_occupants().
    """
    mutable_map: Dict[
        GridPoint,
        List[StonePlacement]
    ] = {}

    for placement in placements:
        for corner in placement.rectangle.corners:
            mutable_map.setdefault(
                corner,
                [],
            ).append(placement)

    return {
        point: tuple(items)
        for point, items in mutable_map.items()
    }


def points_with_four_or_more_stone_corners(
    placements: Iterable[StonePlacement],
) -> Dict[GridPoint, Tuple[StonePlacement, ...]]:
    """Return points where at least four stone corners meet."""
    return {
        point: stones
        for point, stones in corner_meeting_map(
            placements
        ).items()
        if len(stones) >= 4
    }


# =========================================================
# Quadrant-based corner analysis
# =========================================================

@dataclass(frozen=True)
class PointQuadrants:
    """
    Placements occupying the four grid-cell quadrants around a point.

    For point (x, y):

        upper_left  cell: (x-1, y-1)
        upper_right cell: (x,   y-1)
        lower_left  cell: (x-1, y)
        lower_right cell: (x,   y)
    """

    upper_left: Optional[StonePlacement]
    upper_right: Optional[StonePlacement]
    lower_left: Optional[StonePlacement]
    lower_right: Optional[StonePlacement]

    @property
    def placements(self) -> Tuple[StonePlacement, ...]:
        """Return distinct nonempty placements."""
        distinct: Dict[int, StonePlacement] = {}

        for placement in (
            self.upper_left,
            self.upper_right,
            self.lower_left,
            self.lower_right,
        ):
            if placement is not None:
                distinct[placement.placement_id] = placement

        return tuple(distinct.values())

    @property
    def occupied_quadrant_count(self) -> int:
        """Return number of occupied surrounding quadrants."""
        return sum(
            placement is not None
            for placement in (
                self.upper_left,
                self.upper_right,
                self.lower_left,
                self.lower_right,
            )
        )

    @property
    def distinct_placement_count(self) -> int:
        """Return the number of distinct stones around the point."""
        return len(self.placements)

    @property
    def is_four_stone_meeting(self) -> bool:
        """
        Return True when all four quadrants belong to four
        separate stones.
        """
        return (
            self.occupied_quadrant_count == 4
            and self.distinct_placement_count == 4
        )


def build_cell_occupancy_map(
    placements: Iterable[StonePlacement],
) -> Dict[GridPoint, StonePlacement]:
    """
    Build a map from each occupied grid cell to its placement.

    Raises GeometryError when placements overlap.
    """
    occupancy: Dict[GridPoint, StonePlacement] = {}

    for placement in placements:
        for cell in placement.rectangle.occupied_cells():
            existing = occupancy.get(cell)

            if existing is not None:
                raise GeometryError(
                    "Overlapping placements detected: "
                    f"{existing.placement_id} and "
                    f"{placement.placement_id} at cell "
                    f"({cell.x}, {cell.y})."
                )

            occupancy[cell] = placement

    return occupancy


def quadrant_occupants(
    point: GridPoint,
    occupancy: Dict[GridPoint, StonePlacement],
) -> PointQuadrants:
    """Return the four placement quadrants surrounding a point."""
    return PointQuadrants(
        upper_left=occupancy.get(
            GridPoint(point.x - 1, point.y - 1)
        ),
        upper_right=occupancy.get(
            GridPoint(point.x, point.y - 1)
        ),
        lower_left=occupancy.get(
            GridPoint(point.x - 1, point.y)
        ),
        lower_right=occupancy.get(
            GridPoint(point.x, point.y)
        ),
    )


def four_stone_meeting_points(
    placements: Iterable[StonePlacement],
    *,
    patio: Optional[Patio] = None,
) -> Dict[GridPoint, PointQuadrants]:
    """
    Return every interior point where four separate stones meet.

    This is the recommended geometric test for the
    'no four corners meeting' rule.
    """
    placement_list = tuple(placements)
    occupancy = build_cell_occupancy_map(placement_list)

    if patio is not None:
        min_x = 1
        min_y = 1
        max_x = patio.width_grid - 1
        max_y = patio.height_grid - 1

    elif occupancy:
        xs = [cell.x for cell in occupancy]
        ys = [cell.y for cell in occupancy]

        min_x = min(xs) + 1
        min_y = min(ys) + 1
        max_x = max(xs) + 1
        max_y = max(ys) + 1

    else:
        return {}

    meetings: Dict[GridPoint, PointQuadrants] = {}

    for y in range(min_y, max_y + 1):
        for x in range(min_x, max_x + 1):
            point = GridPoint(x, y)
            quadrants = quadrant_occupants(
                point,
                occupancy,
            )

            if quadrants.is_four_stone_meeting:
                meetings[point] = quadrants

    return meetings


# =========================================================
# Seam analysis
# =========================================================

@dataclass(frozen=True)
class SeamSegment:
    """
    A boundary segment shared by two separate stones.

    The edge may represent one unit or a merged straight seam.
    """

    edge: Edge
    first_placement_id: int
    second_placement_id: int

    def __post_init__(self) -> None:
        if self.first_placement_id == self.second_placement_id:
            raise GeometryError(
                "A seam must separate two different stones."
            )

    @property
    def length_grid(self) -> int:
        return self.edge.length_grid

    @property
    def length_ft(self) -> float:
        return self.edge.length_ft

    @property
    def orientation(self) -> Orientation:
        return self.edge.orientation


def shared_seam_segments(
    placements: Sequence[StonePlacement],
) -> Tuple[SeamSegment, ...]:
    """
    Return shared seams between all pairs of placements.

    Seams are returned as maximal overlap edges for each pair of
    touching rectangle sides.
    """
    seams: List[SeamSegment] = []

    for index, first in enumerate(placements):
        for second in placements[index + 1:]:
            for side_a, side_b, overlap_length in (
                first.rectangle.shared_sides(second.rectangle)
            ):
                if overlap_length <= 0:
                    continue

                edge_a = first.rectangle.edge(side_a)
                edge_b = second.rectangle.edge(side_b)

                overlap_edge = overlapping_edge(
                    edge_a,
                    edge_b,
                )

                if overlap_edge is not None:
                    seams.append(
                        SeamSegment(
                            edge=overlap_edge,
                            first_placement_id=first.placement_id,
                            second_placement_id=second.placement_id,
                        )
                    )

    return tuple(seams)


def overlapping_edge(
    first: Edge,
    second: Edge,
) -> Optional[Edge]:
    """Return the positive collinear overlap of two edges."""
    if not first.is_collinear_with(second):
        return None

    first_start, first_end = first.interval
    second_start, second_end = second.interval

    overlap_start = max(first_start, second_start)
    overlap_end = min(first_end, second_end)

    if overlap_start >= overlap_end:
        return None

    fixed = first.fixed_coordinate

    if first.orientation == Orientation.HORIZONTAL:
        return Edge(
            GridPoint(overlap_start, fixed),
            GridPoint(overlap_end, fixed),
        )

    return Edge(
        GridPoint(fixed, overlap_start),
        GridPoint(fixed, overlap_end),
    )


def merge_collinear_edges(
    edges: Iterable[Edge],
) -> Tuple[Edge, ...]:
    """
    Merge overlapping or immediately adjacent collinear edges.

    Useful for calculating long continuous seam runs.
    """
    groups: Dict[
        Tuple[Orientation, int],
        List[Tuple[int, int]]
    ] = {}

    for edge in edges:
        key = (
            edge.orientation,
            edge.fixed_coordinate,
        )

        groups.setdefault(
            key,
            [],
        ).append(edge.interval)

    merged_edges: List[Edge] = []

    for (
        orientation,
        fixed_coordinate,
    ), intervals in groups.items():
        intervals.sort()

        current_start, current_end = intervals[0]

        for next_start, next_end in intervals[1:]:
            if next_start <= current_end:
                current_end = max(
                    current_end,
                    next_end,
                )
            else:
                merged_edges.append(
                    edge_from_interval(
                        orientation,
                        fixed_coordinate,
                        current_start,
                        current_end,
                    )
                )

                current_start, current_end = (
                    next_start,
                    next_end,
                )

        merged_edges.append(
            edge_from_interval(
                orientation,
                fixed_coordinate,
                current_start,
                current_end,
            )
        )

    return tuple(
        sorted(
            merged_edges,
            key=lambda edge: (
                edge.orientation.value,
                edge.fixed_coordinate,
                edge.interval,
            ),
        )
    )


def longest_continuous_seam_grid(
    placements: Sequence[StonePlacement],
) -> int:
    """Return the longest merged straight seam in grid units."""
    seams = shared_seam_segments(placements)

    if not seams:
        return 0

    merged = merge_collinear_edges(
        seam.edge for seam in seams
    )

    return max(
        edge.length_grid
        for edge in merged
    )


# =========================================================
# Layout measurements
# =========================================================

def total_covered_area_grid(
    placements: Iterable[StonePlacement],
) -> int:
    """Return summed placement area in grid cells."""
    return sum(
        placement.rectangle.area_grid
        for placement in placements
    )


def total_covered_area_sq_ft(
    placements: Iterable[StonePlacement],
) -> float:
    """Return summed placement area in square feet."""
    return sum(
        placement.area_sq_ft
        for placement in placements
    )


def coverage_ratio(
    placements: Iterable[StonePlacement],
    patio: Patio,
) -> float:
    """Return covered patio proportion from 0.0 to 1.0."""
    patio_area_grid = (
        patio.width_grid
        * patio.height_grid
    )

    if patio_area_grid == 0:
        return 0.0

    return (
        total_covered_area_grid(placements)
        / patio_area_grid
    )


def uncovered_cells(
    placements: Iterable[StonePlacement],
    patio: Patio,
) -> Set[GridPoint]:
    """Return all unoccupied patio grid cells."""
    occupied = set(
        build_cell_occupancy_map(placements)
    )

    patio_cells = {
        GridPoint(x, y)
        for y in range(patio.height_grid)
        for x in range(patio.width_grid)
    }

    return patio_cells - occupied


def layout_center_of_area(
    placements: Iterable[StonePlacement],
) -> Optional[Tuple[float, float]]:
    """
    Return the area-weighted center of all placements.

    This supports the visual-weight-balance score.
    """
    placement_list = tuple(placements)

    total_area = sum(
        placement.rectangle.area_grid
        for placement in placement_list
    )

    if total_area == 0:
        return None

    weighted_x = 0.0
    weighted_y = 0.0

    for placement in placement_list:
        center_x, center_y = placement.center
        area = placement.rectangle.area_grid

        weighted_x += center_x * area
        weighted_y += center_y * area

    return (
        weighted_x / total_area,
        weighted_y / total_area,
    )


def visual_balance_offset(
    placements: Iterable[StonePlacement],
    patio: Patio,
) -> float:
    """
    Return the distance between the layout's area-weighted center
    and the patio center.

    A smaller value indicates better visual weight balance.
    """
    layout_center = layout_center_of_area(placements)

    if layout_center is None:
        return math.inf

    patio_center = (
        patio.width_grid / 2.0,
        patio.height_grid / 2.0,
    )

    return math.hypot(
        layout_center[0] - patio_center[0],
        layout_center[1] - patio_center[1],
    )


# =========================================================
# Conversion functions
# =========================================================

def feet_to_grid(
    feet: float,
    *,
    grid_size: float = GRID_SIZE,
    tolerance: float = 1e-9,
) -> int:
    """
    Convert feet to integer grid units.

    Raises GridConversionError when the value is not an exact
    multiple of the configured grid size.
    """
    if isinstance(feet, bool) or not isinstance(
        feet,
        (int, float),
    ):
        raise TypeError(
            "feet must be numeric."
        )

    if feet < 0:
        raise GridConversionError(
            "Feet values cannot be negative."
        )

    if grid_size <= 0:
        raise GridConversionError(
            "grid_size must be greater than zero."
        )

    raw_units = feet / grid_size
    rounded_units = round(raw_units)

    if not math.isclose(
        raw_units,
        rounded_units,
        abs_tol=tolerance,
    ):
        raise GridConversionError(
            f"{feet} feet is not an exact multiple of "
            f"the {grid_size}-foot grid."
        )

    return int(rounded_units)


def grid_to_feet(
    grid_units: float,
    *,
    grid_size: float = GRID_SIZE,
) -> float:
    """Convert grid units to feet."""
    if isinstance(grid_units, bool) or not isinstance(
        grid_units,
        (int, float),
    ):
        raise TypeError(
            "grid_units must be numeric."
        )

    return grid_units * grid_size


def feet_dimensions_to_grid(
    width_ft: float,
    height_ft: float,
) -> GridDimensions:
    """Convert width and height from feet to grid units."""
    return (
        feet_to_grid(width_ft),
        feet_to_grid(height_ft),
    )


def grid_dimensions_to_feet(
    width_grid: int,
    height_grid: int,
) -> FeetDimensions:
    """Convert width and height from grid units to feet."""
    return (
        grid_to_feet(width_grid),
        grid_to_feet(height_grid),
    )


# =========================================================
# Utility functions
# =========================================================

def normalize_edge_points(
    first: GridPoint,
    second: GridPoint,
) -> Tuple[GridPoint, GridPoint]:
    """Return edge endpoints in consistent ascending order."""
    if first.y == second.y:
        return (
            (first, second)
            if first.x < second.x
            else (second, first)
        )

    return (
        (first, second)
        if first.y < second.y
        else (second, first)
    )


def edge_from_interval(
    orientation: Orientation,
    fixed_coordinate: int,
    interval_start: int,
    interval_end: int,
) -> Edge:
    """Create an edge from orientation and interval data."""
    if interval_start >= interval_end:
        raise GeometryError(
            "Edge interval must have positive length."
        )

    if orientation == Orientation.HORIZONTAL:
        return Edge(
            GridPoint(interval_start, fixed_coordinate),
            GridPoint(interval_end, fixed_coordinate),
        )

    return Edge(
        GridPoint(fixed_coordinate, interval_start),
        GridPoint(fixed_coordinate, interval_end),
    )


def validate_integer(
    value: int,
    label: str,
) -> None:
    """Validate an integer, excluding bool."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidCoordinateError(
            f"{label} must be an integer."
        )


def validate_positive_integer(
    value: int,
    label: str,
) -> None:
    """Validate an integer greater than zero."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidDimensionError(
            f"{label} must be an integer."
        )

    if value <= 0:
        raise InvalidDimensionError(
            f"{label} must be greater than zero."
        )


# =========================================================
# Module tests
# =========================================================

if __name__ == "__main__":
    test_patio = Patio(
        width_ft=12.0,
        height_ft=10.0,
    )

    first = StonePlacement(
        placement_id=1,
        stone_name="2x3",
        rectangle=GridRectangle(
            x=4,
            y=4,
            width=4,
            height=6,
        ),
        rotated=False,
    )

    second = StonePlacement(
        placement_id=2,
        stone_name="1.5x2",
        rectangle=GridRectangle(
            x=8,
            y=5,
            width=3,
            height=4,
        ),
        rotated=False,
    )

    third = StonePlacement(
        placement_id=3,
        stone_name="1x1",
        rectangle=GridRectangle(
            x=8,
            y=9,
            width=2,
            height=2,
        ),
        rotated=False,
    )

    placements = (
        first,
        second,
        third,
    )

    print("Geometry module test")
    print("-" * 50)

    print(
        "Patio grid:",
        test_patio.width_grid,
        "x",
        test_patio.height_grid,
    )

    print(
        "First stone dimensions:",
        first.width_ft,
        "x",
        first.height_ft,
        "feet",
    )

    print(
        "First and second overlap:",
        first.overlaps(second),
    )

    print(
        "First and second share an edge:",
        first.shares_edge_with(second),
    )

    print(
        "Shared edge:",
        first.shared_edge_length_grid(second),
        "grid units",
    )

    print(
        "Second and third share an edge:",
        second.shares_edge_with(third),
    )

    print(
        "All placements fit patio:",
        all(
            fits_inside_patio(
                placement.rectangle,
                test_patio,
            )
            for placement in placements
        ),
    )

    print(
        "Covered area:",
        total_covered_area_sq_ft(placements),
        "square feet",
    )

    print(
        "Coverage ratio:",
        f"{coverage_ratio(placements, test_patio):.2%}",
    )

    print(
        "Visual balance offset:",
        f"{visual_balance_offset(placements, test_patio):.3f}",
        "grid units",
    )

    print(
        "Longest continuous seam:",
        longest_continuous_seam_grid(placements),
        "grid units",
    )

    meetings = four_stone_meeting_points(
        placements,
        patio=test_patio,
    )

    print(
        "Four-stone meeting points:",
        len(meetings),
    )
