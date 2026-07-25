"""
=========================================================
constraints.py

Project:
    Artistic Patio Generator

Purpose:
    Validate proposed stone placements against all required
    patio-layout rules.

Responsibilities:
    - Keep stones inside the patio.
    - Prevent stone overlap.
    - Prevent identical-size stones from sharing an edge.
    - Prevent four separate stone corners from meeting.
    - Optionally limit long straight seams.
    - Optionally require staggered joints.
    - Optionally restrict excessive border contact.
    - Optionally discourage isolated gaps and narrow cavities.
    - Return detailed validation results and failure reasons.

This module does not choose which stone to place or where.
That responsibility belongs to placement.py.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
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
    GeometryError,
    GridPoint,
    GridRectangle,
    Orientation,
    Side,
    StonePlacement,
    border_contact_length_grid,
    build_cell_occupancy_map,
    edge_adjacent_pairs,
    fits_inside_patio,
    four_stone_meeting_points,
    longest_continuous_seam_grid,
    merge_collinear_edges,
    overlapping_edge,
    patio_rectangle,
    same_type_edge_adjacent_pairs,
    shared_seam_segments,
)
from settings import Patio


# =========================================================
# Constraint identifiers
# =========================================================

class ConstraintCode(str, Enum):
    """Machine-readable placement validation codes."""

    VALID = "valid"

    OUTSIDE_PATIO = "outside_patio"

    OVERLAP = "overlap"

    SAME_TYPE_EDGE_ADJACENCY = "same_type_edge_adjacency"

    FOUR_STONES_MEETING = "four_stones_meeting"

    LONG_STRAIGHT_SEAM = "long_straight_seam"

    FULL_LENGTH_JOINT_ALIGNMENT = "full_length_joint_alignment"

    EXCESSIVE_BORDER_CONTACT = "excessive_border_contact"

    NARROW_GAP = "narrow_gap"

    ENCLOSED_EMPTY_REGION = "enclosed_empty_region"

    DISCONNECTED_PLACEMENT = "disconnected_placement"

    INVALID_PLACEMENT_ID = "invalid_placement_id"

    DUPLICATE_PLACEMENT_ID = "duplicate_placement_id"

    UNKNOWN_ERROR = "unknown_error"


# =========================================================
# Constraint severity
# =========================================================

class ConstraintSeverity(str, Enum):
    """
    Severity of a constraint result.

    ERROR:
        Placement cannot be accepted.

    WARNING:
        Placement is legal but aesthetically undesirable.

    INFORMATION:
        Informational observation only.
    """

    ERROR = "error"
    WARNING = "warning"
    INFORMATION = "information"


# =========================================================
# Individual issue
# =========================================================

@dataclass(frozen=True)
class ConstraintIssue:
    """One constraint failure or warning."""

    code: ConstraintCode

    message: str

    severity: ConstraintSeverity = ConstraintSeverity.ERROR

    placement_ids: Tuple[int, ...] = ()

    points: Tuple[GridPoint, ...] = ()

    edges: Tuple[Edge, ...] = ()

    measured_value: Optional[float] = None

    permitted_value: Optional[float] = None


# =========================================================
# Complete validation result
# =========================================================

@dataclass(frozen=True)
class ConstraintResult:
    """Complete validation result for a proposed placement."""

    is_valid: bool

    issues: Tuple[ConstraintIssue, ...] = ()

    @property
    def errors(self) -> Tuple[ConstraintIssue, ...]:
        """Return only errors."""
        return tuple(
            issue
            for issue in self.issues
            if issue.severity == ConstraintSeverity.ERROR
        )

    @property
    def warnings(self) -> Tuple[ConstraintIssue, ...]:
        """Return only warnings."""
        return tuple(
            issue
            for issue in self.issues
            if issue.severity == ConstraintSeverity.WARNING
        )

    @property
    def information(self) -> Tuple[ConstraintIssue, ...]:
        """Return informational issues."""
        return tuple(
            issue
            for issue in self.issues
            if issue.severity == ConstraintSeverity.INFORMATION
        )

    @property
    def primary_issue(self) -> Optional[ConstraintIssue]:
        """Return the first error, warning, or informational issue."""
        return self.issues[0] if self.issues else None

    def contains(self, code: ConstraintCode) -> bool:
        """Return whether a particular issue code is present."""
        return any(
            issue.code == code
            for issue in self.issues
        )


# =========================================================
# Constraint configuration
# =========================================================

@dataclass(frozen=True)
class ConstraintConfig:
    """
    Configuration for legal and aesthetic placement rules.

    Hard constraints normally reject a placement immediately.

    Aesthetic constraints can be configured either as hard
    constraints or warnings.

    prohibit_same_type_edge_adjacency:
        Prevent stones with the same canonical stone_name from
        sharing positive edge length. Rotation does not change
        the canonical stone name.

    prohibit_four_stone_meetings:
        Prevent a point at which all four surrounding quadrants
        belong to four separate stones.

    require_connected_growth:
        After the first stone, every new stone must share an edge
        with at least one existing stone. Corner-only contact does
        not count.

    max_straight_seam_grid:
        Maximum permitted continuous straight internal seam in
        grid units. None disables this rule.

        On a 0.5-foot grid:
            8 grid units = 4 feet.

    prohibit_full_length_joint_alignment:
        Reject a new stone if one complete side aligns with a
        continuous existing joint rather than being staggered.

    max_border_contact_ratio:
        Maximum fraction of the candidate stone perimeter that may
        touch the patio border. This is normally left at 1.0 while
        filling the border.

    reject_single_cell_gaps:
        Prevent formation of empty gaps only one grid cell wide.

    reject_enclosed_empty_regions:
        Prevent a placement from completely enclosing an empty
        region that can no longer connect to the patio's remaining
        open area.

        This can be computationally expensive, so it may be enabled
        only during later stages of layout generation.

    collect_all_issues:
        When False, validation stops after the first hard error.
    """

    prohibit_same_type_edge_adjacency: bool = True

    prohibit_four_stone_meetings: bool = True

    require_connected_growth: bool = True

    max_straight_seam_grid: Optional[int] = 12

    prohibit_full_length_joint_alignment: bool = True

    max_border_contact_ratio: float = 1.0

    reject_single_cell_gaps: bool = True

    reject_enclosed_empty_regions: bool = False

    collect_all_issues: bool = False

    long_seam_is_error: bool = True

    full_length_alignment_is_error: bool = True

    excessive_border_contact_is_error: bool = False

    narrow_gap_is_error: bool = True

    enclosed_region_is_error: bool = True

    def __post_init__(self) -> None:
        if (
            self.max_straight_seam_grid is not None
            and self.max_straight_seam_grid <= 0
        ):
            raise ValueError(
                "max_straight_seam_grid must be positive or None."
            )

        if not 0.0 <= self.max_border_contact_ratio <= 1.0:
            raise ValueError(
                "max_border_contact_ratio must be between 0.0 and 1.0."
            )


# =========================================================
# Layout state
# =========================================================

@dataclass
class LayoutState:
    """
    Current patio layout supplied to the constraint engine.

    The placement engine may maintain this object and append or
    remove placements during recursive backtracking.
    """

    patio: Patio

    placements: List[StonePlacement] = field(
        default_factory=list
    )

    def placement_ids(self) -> Set[int]:
        """Return all currently used placement IDs."""
        return {
            placement.placement_id
            for placement in self.placements
        }

    def contains_placement_id(
        self,
        placement_id: int,
    ) -> bool:
        """Return whether a placement ID is already used."""
        return placement_id in self.placement_ids()

    def add(self, placement: StonePlacement) -> None:
        """Add a placement without performing validation."""
        if self.contains_placement_id(
            placement.placement_id
        ):
            raise ValueError(
                f"Placement ID {placement.placement_id} "
                "already exists."
            )

        self.placements.append(placement)

    def remove(
        self,
        placement_or_id: StonePlacement | int,
    ) -> StonePlacement:
        """
        Remove and return a placement.

        Accepts either the placement object or its ID.
        """
        placement_id = (
            placement_or_id.placement_id
            if isinstance(
                placement_or_id,
                StonePlacement,
            )
            else placement_or_id
        )

        for index, placement in enumerate(
            self.placements
        ):
            if placement.placement_id == placement_id:
                return self.placements.pop(index)

        raise KeyError(
            f"Placement ID {placement_id} does not exist."
        )

    def clone(self) -> LayoutState:
        """Return an independent shallow placement copy."""
        return LayoutState(
            patio=self.patio,
            placements=list(self.placements),
        )

    def placements_with_candidate(
        self,
        candidate: StonePlacement,
    ) -> Tuple[StonePlacement, ...]:
        """Return existing placements plus one candidate."""
        return (
            *self.placements,
            candidate,
        )


# =========================================================
# Constraint engine
# =========================================================

class ConstraintEngine:
    """
    Validates candidate placements against the active layout.

    Typical use:

        engine = ConstraintEngine()

        result = engine.validate(
            candidate,
            layout_state,
        )

        if result.is_valid:
            layout_state.add(candidate)
    """

    def __init__(
        self,
        config: Optional[ConstraintConfig] = None,
    ) -> None:
        self.config = config or ConstraintConfig()

    # -----------------------------------------------------
    # Public validation
    # -----------------------------------------------------

    def validate(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> ConstraintResult:
        """
        Validate one proposed stone placement.

        The candidate is not added to state by this method.
        """
        issues: List[ConstraintIssue] = []

        checks = (
            self._check_placement_id,
            self._check_inside_patio,
            self._check_overlap,
            self._check_connected_growth,
            self._check_same_type_adjacency,
            self._check_four_stone_meeting,
            self._check_long_straight_seam,
            self._check_full_length_joint_alignment,
            self._check_border_contact,
            self._check_narrow_gaps,
            self._check_enclosed_empty_regions,
        )

        for check in checks:
            issue = check(
                candidate,
                state,
            )

            if issue is None:
                continue

            if isinstance(issue, tuple):
                issues.extend(issue)
            else:
                issues.append(issue)

            if (
                not self.config.collect_all_issues
                and any(
                    current.severity
                    == ConstraintSeverity.ERROR
                    for current in issues
                )
            ):
                break

        is_valid = not any(
            issue.severity == ConstraintSeverity.ERROR
            for issue in issues
        )

        return ConstraintResult(
            is_valid=is_valid,
            issues=tuple(issues),
        )

    def can_place(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> bool:
        """Return True when a candidate passes all hard rules."""
        return self.validate(
            candidate,
            state,
        ).is_valid

    def validate_complete_layout(
        self,
        state: LayoutState,
    ) -> ConstraintResult:
        """
        Validate all placements in an existing layout.

        This is useful before scoring or PDF generation.
        """
        issues: List[ConstraintIssue] = []

        ids = [
            placement.placement_id
            for placement in state.placements
        ]

        if len(ids) != len(set(ids)):
            issues.append(
                ConstraintIssue(
                    code=ConstraintCode.DUPLICATE_PLACEMENT_ID,
                    message=(
                        "The layout contains duplicate "
                        "placement IDs."
                    ),
                )
            )

        for placement in state.placements:
            if not fits_inside_patio(
                placement.rectangle,
                state.patio,
            ):
                issues.append(
                    ConstraintIssue(
                        code=ConstraintCode.OUTSIDE_PATIO,
                        message=(
                            f"Stone {placement.placement_id} lies "
                            "outside the patio."
                        ),
                        placement_ids=(
                            placement.placement_id,
                        ),
                    )
                )

        for index, first in enumerate(
            state.placements
        ):
            for second in state.placements[
                index + 1:
            ]:
                if first.overlaps(second):
                    issues.append(
                        ConstraintIssue(
                            code=ConstraintCode.OVERLAP,
                            message=(
                                f"Stones {first.placement_id} and "
                                f"{second.placement_id} overlap."
                            ),
                            placement_ids=(
                                first.placement_id,
                                second.placement_id,
                            ),
                        )
                    )

        if (
            self.config
            .prohibit_same_type_edge_adjacency
        ):
            for (
                first,
                second,
                shared_length,
            ) in same_type_edge_adjacent_pairs(
                state.placements
            ):
                issues.append(
                    ConstraintIssue(
                        code=(
                            ConstraintCode
                            .SAME_TYPE_EDGE_ADJACENCY
                        ),
                        message=(
                            f"Same-size stones "
                            f"{first.placement_id} and "
                            f"{second.placement_id} share an edge."
                        ),
                        placement_ids=(
                            first.placement_id,
                            second.placement_id,
                        ),
                        measured_value=float(
                            shared_length
                        ),
                    )
                )

        if self.config.prohibit_four_stone_meetings:
            meetings = four_stone_meeting_points(
                state.placements,
                patio=state.patio,
            )

            for point, quadrants in meetings.items():
                issues.append(
                    ConstraintIssue(
                        code=(
                            ConstraintCode
                            .FOUR_STONES_MEETING
                        ),
                        message=(
                            "Four separate stones meet at "
                            f"grid point ({point.x}, {point.y})."
                        ),
                        placement_ids=tuple(
                            sorted(
                                placement.placement_id
                                for placement
                                in quadrants.placements
                            )
                        ),
                        points=(point,),
                    )
                )

        if (
            self.config.max_straight_seam_grid
            is not None
        ):
            longest = longest_continuous_seam_grid(
                state.placements
            )

            if (
                longest
                > self.config.max_straight_seam_grid
            ):
                issues.append(
                    ConstraintIssue(
                        code=(
                            ConstraintCode
                            .LONG_STRAIGHT_SEAM
                        ),
                        message=(
                            "The layout contains a straight seam "
                            f"of {longest} grid units."
                        ),
                        severity=self._severity(
                            self.config.long_seam_is_error
                        ),
                        measured_value=float(longest),
                        permitted_value=float(
                            self.config
                            .max_straight_seam_grid
                        ),
                    )
                )

        return ConstraintResult(
            is_valid=not any(
                issue.severity
                == ConstraintSeverity.ERROR
                for issue in issues
            ),
            issues=tuple(issues),
        )

    # -----------------------------------------------------
    # Individual checks
    # -----------------------------------------------------

    def _check_placement_id(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if candidate.placement_id <= 0:
            return ConstraintIssue(
                code=ConstraintCode.INVALID_PLACEMENT_ID,
                message=(
                    "Placement IDs must be positive integers."
                ),
                placement_ids=(
                    candidate.placement_id,
                ),
            )

        if state.contains_placement_id(
            candidate.placement_id
        ):
            return ConstraintIssue(
                code=ConstraintCode.DUPLICATE_PLACEMENT_ID,
                message=(
                    f"Placement ID {candidate.placement_id} "
                    "is already in use."
                ),
                placement_ids=(
                    candidate.placement_id,
                ),
            )

        return None

    def _check_inside_patio(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if fits_inside_patio(
            candidate.rectangle,
            state.patio,
        ):
            return None

        return ConstraintIssue(
            code=ConstraintCode.OUTSIDE_PATIO,
            message=(
                f"Stone {candidate.placement_id} would extend "
                "outside the patio boundary."
            ),
            placement_ids=(
                candidate.placement_id,
            ),
        )

    def _check_overlap(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        overlapping_ids = tuple(
            placement.placement_id
            for placement in state.placements
            if candidate.overlaps(placement)
        )

        if not overlapping_ids:
            return None

        return ConstraintIssue(
            code=ConstraintCode.OVERLAP,
            message=(
                f"Stone {candidate.placement_id} overlaps "
                f"{len(overlapping_ids)} existing stone(s)."
            ),
            placement_ids=(
                candidate.placement_id,
                *overlapping_ids,
            ),
        )

    def _check_connected_growth(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if not self.config.require_connected_growth:
            return None

        if not state.placements:
            return None

        if any(
            candidate.shares_edge_with(existing)
            for existing in state.placements
        ):
            return None

        return ConstraintIssue(
            code=ConstraintCode.DISCONNECTED_PLACEMENT,
            message=(
                f"Stone {candidate.placement_id} does not "
                "share an edge with the existing patio layout."
            ),
            placement_ids=(
                candidate.placement_id,
            ),
        )

    def _check_same_type_adjacency(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if (
            not self.config
            .prohibit_same_type_edge_adjacency
        ):
            return None

        touching = []

        total_shared = 0

        for existing in state.placements:
            if not candidate.is_same_size_type(existing):
                continue

            shared_length = (
                candidate.shared_edge_length_grid(
                    existing
                )
            )

            if shared_length > 0:
                touching.append(
                    existing.placement_id
                )
                total_shared += shared_length

        if not touching:
            return None

        return ConstraintIssue(
            code=(
                ConstraintCode
                .SAME_TYPE_EDGE_ADJACENCY
            ),
            message=(
                f"Stone {candidate.placement_id} would share "
                "an edge with another stone of the same size."
            ),
            placement_ids=(
                candidate.placement_id,
                *touching,
            ),
            measured_value=float(total_shared),
            permitted_value=0.0,
        )

    def _check_four_stone_meeting(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if (
            not self.config
            .prohibit_four_stone_meetings
        ):
            return None

        placements = (
            *state.placements,
            candidate,
        )

        try:
            meetings = four_stone_meeting_points(
                placements,
                patio=state.patio,
            )
        except GeometryError:
            # Overlap is handled separately. This avoids hiding
            # the more specific overlap message.
            return None

        relevant = {
            point: quadrants
            for point, quadrants in meetings.items()
            if any(
                placement.placement_id
                == candidate.placement_id
                for placement in quadrants.placements
            )
        }

        if not relevant:
            return None

        placement_ids: Set[int] = set()
        points = []

        for point, quadrants in relevant.items():
            points.append(point)

            placement_ids.update(
                placement.placement_id
                for placement in quadrants.placements
            )

        return ConstraintIssue(
            code=ConstraintCode.FOUR_STONES_MEETING,
            message=(
                f"Stone {candidate.placement_id} would create "
                f"{len(points)} point(s) where four separate "
                "stones meet."
            ),
            placement_ids=tuple(
                sorted(placement_ids)
            ),
            points=tuple(points),
        )

    def _check_long_straight_seam(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        maximum = self.config.max_straight_seam_grid

        if maximum is None:
            return None

        placements = (
            *state.placements,
            candidate,
        )

        longest = longest_continuous_seam_grid(
            placements
        )

        if longest <= maximum:
            return None

        return ConstraintIssue(
            code=ConstraintCode.LONG_STRAIGHT_SEAM,
            message=(
                f"Stone {candidate.placement_id} would create "
                f"a straight internal seam of {longest} grid "
                f"units; the configured maximum is {maximum}."
            ),
            severity=self._severity(
                self.config.long_seam_is_error
            ),
            placement_ids=(
                candidate.placement_id,
            ),
            measured_value=float(longest),
            permitted_value=float(maximum),
        )

    def _check_full_length_joint_alignment(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if (
            not self.config
            .prohibit_full_length_joint_alignment
        ):
            return None

        violating_edges = (
            find_full_length_joint_alignments(
                candidate,
                state.placements,
            )
        )

        if not violating_edges:
            return None

        return ConstraintIssue(
            code=(
                ConstraintCode
                .FULL_LENGTH_JOINT_ALIGNMENT
            ),
            message=(
                f"Stone {candidate.placement_id} would align "
                "one of its complete sides with an existing "
                "continuous joint instead of staggering it."
            ),
            severity=self._severity(
                self.config
                .full_length_alignment_is_error
            ),
            placement_ids=(
                candidate.placement_id,
            ),
            edges=violating_edges,
        )

    def _check_border_contact(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        maximum_ratio = (
            self.config.max_border_contact_ratio
        )

        if maximum_ratio >= 1.0:
            return None

        perimeter = (
            candidate.rectangle.perimeter_grid()
        )

        if perimeter <= 0:
            return None

        contact = border_contact_length_grid(
            candidate.rectangle,
            state.patio,
        )

        ratio = contact / perimeter

        if ratio <= maximum_ratio:
            return None

        return ConstraintIssue(
            code=(
                ConstraintCode
                .EXCESSIVE_BORDER_CONTACT
            ),
            message=(
                f"Stone {candidate.placement_id} places "
                f"{ratio:.1%} of its perimeter on the patio "
                f"border; the configured maximum is "
                f"{maximum_ratio:.1%}."
            ),
            severity=self._severity(
                self.config
                .excessive_border_contact_is_error
            ),
            placement_ids=(
                candidate.placement_id,
            ),
            measured_value=ratio,
            permitted_value=maximum_ratio,
        )

    def _check_narrow_gaps(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if not self.config.reject_single_cell_gaps:
            return None

        placements = (
            *state.placements,
            candidate,
        )

        try:
            occupancy = build_cell_occupancy_map(
                placements
            )
        except GeometryError:
            return None

        narrow_cells = find_single_cell_traps(
            occupancy=occupancy,
            patio=state.patio,
            candidate=candidate,
        )

        if not narrow_cells:
            return None

        return ConstraintIssue(
            code=ConstraintCode.NARROW_GAP,
            message=(
                f"Stone {candidate.placement_id} would create "
                f"{len(narrow_cells)} isolated one-cell gap(s)."
            ),
            severity=self._severity(
                self.config.narrow_gap_is_error
            ),
            placement_ids=(
                candidate.placement_id,
            ),
            points=tuple(
                sorted(narrow_cells)
            ),
        )

    def _check_enclosed_empty_regions(
        self,
        candidate: StonePlacement,
        state: LayoutState,
    ) -> Optional[ConstraintIssue]:
        if (
            not self.config
            .reject_enclosed_empty_regions
        ):
            return None

        placements = (
            *state.placements,
            candidate,
        )

        try:
            occupancy = build_cell_occupancy_map(
                placements
            )
        except GeometryError:
            return None

        enclosed = find_enclosed_empty_regions(
            occupancy=occupancy,
            patio=state.patio,
        )

        if not enclosed:
            return None

        affected_points = tuple(
            sorted(
                point
                for region in enclosed
                for point in region
            )
        )

        return ConstraintIssue(
            code=(
                ConstraintCode
                .ENCLOSED_EMPTY_REGION
            ),
            message=(
                f"Stone {candidate.placement_id} would enclose "
                f"{len(enclosed)} inaccessible empty region(s)."
            ),
            severity=self._severity(
                self.config.enclosed_region_is_error
            ),
            placement_ids=(
                candidate.placement_id,
            ),
            points=affected_points,
        )

    # -----------------------------------------------------
    # Helpers
    # -----------------------------------------------------

    @staticmethod
    def _severity(
        is_error: bool,
    ) -> ConstraintSeverity:
        return (
            ConstraintSeverity.ERROR
            if is_error
            else ConstraintSeverity.WARNING
        )


# =========================================================
# Full-length joint alignment
# =========================================================

def find_full_length_joint_alignments(
    candidate: StonePlacement,
    existing: Sequence[StonePlacement],
) -> Tuple[Edge, ...]:
    """
    Return candidate sides fully aligned with existing seams.

    This detects a condition such as:

        +----------+
        | Existing |
        +----------+  <- long existing joint
        | Candidate|
        +----------+

    A complete candidate side lying on a continuous existing
    internal seam is aesthetically repetitive and insufficiently
    staggered.

    This function only evaluates seams already present between
    existing stones.
    """
    if len(existing) < 2:
        return ()

    seams = shared_seam_segments(existing)

    if not seams:
        return ()

    merged_existing_seams = merge_collinear_edges(
        seam.edge
        for seam in seams
    )

    violating: List[Edge] = []

    for candidate_edge in (
        candidate.rectangle.edges.values()
    ):
        candidate_start, candidate_end = (
            candidate_edge.interval
        )

        for seam_edge in merged_existing_seams:
            if not candidate_edge.is_collinear_with(
                seam_edge
            ):
                continue

            seam_start, seam_end = seam_edge.interval

            if (
                seam_start <= candidate_start
                and seam_end >= candidate_end
            ):
                violating.append(
                    candidate_edge
                )
                break

    return tuple(violating)


# =========================================================
# Narrow-gap detection
# =========================================================

def find_single_cell_traps(
    occupancy: Mapping[
        GridPoint,
        StonePlacement,
    ],
    patio: Patio,
    candidate: Optional[StonePlacement] = None,
) -> Set[GridPoint]:
    """
    Find empty grid cells enclosed on all four orthogonal sides.

    A one-cell trap cannot be filled by any available stone in the
    current project because the smallest stone is 1 x 1 foot,
    which occupies 2 x 2 half-foot grid cells.

    When candidate is provided, only cells near its perimeter are
    inspected for efficiency.
    """
    if candidate is None:
        cells_to_check = {
            GridPoint(x, y)
            for y in range(patio.height_grid)
            for x in range(patio.width_grid)
        }

    else:
        cells_to_check = nearby_cells(
            candidate.rectangle,
            patio,
            distance=1,
        )

    trapped: Set[GridPoint] = set()

    for cell in cells_to_check:
        if cell in occupancy:
            continue

        neighbors = orthogonal_neighbors(
            cell,
            patio,
        )

        blocked_count = 0

        for neighbor in neighbors:
            if neighbor is None:
                blocked_count += 1
            elif neighbor in occupancy:
                blocked_count += 1

        if blocked_count == 4:
            trapped.add(cell)

    return trapped


# =========================================================
# Empty-region detection
# =========================================================

def find_enclosed_empty_regions(
    occupancy: Mapping[
        GridPoint,
        StonePlacement,
    ],
    patio: Patio,
) -> Tuple[Set[GridPoint], ...]:
    """
    Return empty regions that do not touch the patio border.

    An empty region touching the border may still be filled during
    center-out growth. A fully enclosed empty region represents a
    cavity surrounded by placed stones.

    This function does not determine whether a region can be tiled
    with the available stone shapes; it only determines whether it
    is geometrically enclosed.
    """
    empty_cells = {
        GridPoint(x, y)
        for y in range(patio.height_grid)
        for x in range(patio.width_grid)
        if GridPoint(x, y) not in occupancy
    }

    visited: Set[GridPoint] = set()

    enclosed_regions: List[
        Set[GridPoint]
    ] = []

    for starting_cell in empty_cells:
        if starting_cell in visited:
            continue

        region: Set[GridPoint] = set()

        stack = [starting_cell]

        touches_border = False

        while stack:
            cell = stack.pop()

            if cell in visited:
                continue

            visited.add(cell)
            region.add(cell)

            if cell_touches_patio_border(
                cell,
                patio,
            ):
                touches_border = True

            for neighbor in valid_orthogonal_neighbors(
                cell,
                patio,
            ):
                if (
                    neighbor in empty_cells
                    and neighbor not in visited
                ):
                    stack.append(neighbor)

        if not touches_border:
            enclosed_regions.append(region)

    return tuple(enclosed_regions)


# =========================================================
# Cell helpers
# =========================================================

def nearby_cells(
    rectangle: GridRectangle,
    patio: Patio,
    *,
    distance: int = 1,
) -> Set[GridPoint]:
    """
    Return patio cells in and around a rectangle.

    The region is clipped to the patio boundary.
    """
    if distance < 0:
        raise ValueError(
            "distance cannot be negative."
        )

    min_x = max(
        0,
        rectangle.left - distance,
    )

    max_x = min(
        patio.width_grid,
        rectangle.right + distance,
    )

    min_y = max(
        0,
        rectangle.top - distance,
    )

    max_y = min(
        patio.height_grid,
        rectangle.bottom + distance,
    )

    return {
        GridPoint(x, y)
        for y in range(min_y, max_y)
        for x in range(min_x, max_x)
    }


def orthogonal_neighbors(
    point: GridPoint,
    patio: Patio,
) -> Tuple[
    Optional[GridPoint],
    Optional[GridPoint],
    Optional[GridPoint],
    Optional[GridPoint],
]:
    """
    Return top, right, bottom, and left neighboring cells.

    A neighbor outside the patio is represented by None.
    """
    potential = (
        GridPoint(
            point.x,
            point.y - 1,
        ),
        GridPoint(
            point.x + 1,
            point.y,
        ),
        GridPoint(
            point.x,
            point.y + 1,
        ),
        GridPoint(
            point.x - 1,
            point.y,
        ),
    )

    return tuple(
        neighbor
        if cell_inside_patio(
            neighbor,
            patio,
        )
        else None
        for neighbor in potential
    )


def valid_orthogonal_neighbors(
    point: GridPoint,
    patio: Patio,
) -> Tuple[GridPoint, ...]:
    """Return only orthogonal neighbors inside the patio."""
    return tuple(
        neighbor
        for neighbor in orthogonal_neighbors(
            point,
            patio,
        )
        if neighbor is not None
    )


def cell_inside_patio(
    point: GridPoint,
    patio: Patio,
) -> bool:
    """Return whether a grid cell coordinate lies in the patio."""
    return (
        0 <= point.x < patio.width_grid
        and 0 <= point.y < patio.height_grid
    )


def cell_touches_patio_border(
    point: GridPoint,
    patio: Patio,
) -> bool:
    """Return whether a cell touches any patio border."""
    return (
        point.x == 0
        or point.y == 0
        or point.x == patio.width_grid - 1
        or point.y == patio.height_grid - 1
    )


# =========================================================
# Convenience factory
# =========================================================

def create_default_constraint_engine() -> ConstraintEngine:
    """
    Create the recommended patio constraint configuration.

    The seam maximum of 12 grid units equals 6 feet on the
    half-foot grid.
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
            long_seam_is_error=True,
            full_length_alignment_is_error=True,
            excessive_border_contact_is_error=False,
            narrow_gap_is_error=True,
            enclosed_region_is_error=True,
        )
    )


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    test_patio = Patio(
        width_ft=12.0,
        height_ft=10.0,
    )

    state = LayoutState(
        patio=test_patio,
    )

    engine = create_default_constraint_engine()

    center_stone = StonePlacement(
        placement_id=1,
        stone_name="2x3",
        rectangle=GridRectangle(
            x=10,
            y=7,
            width=4,
            height=6,
        ),
        rotated=False,
    )

    first_result = engine.validate(
        center_stone,
        state,
    )

    print("First stone:")
    print("Valid:", first_result.is_valid)

    if first_result.is_valid:
        state.add(center_stone)

    adjacent_stone = StonePlacement(
        placement_id=2,
        stone_name="1.5x2",
        rectangle=GridRectangle(
            x=14,
            y=8,
            width=3,
            height=4,
        ),
        rotated=False,
    )

    second_result = engine.validate(
        adjacent_stone,
        state,
    )

    print("\nSecond stone:")
    print("Valid:", second_result.is_valid)

    for issue in second_result.issues:
        print(
            issue.severity.value,
            issue.code.value,
            issue.message,
        )

    if second_result.is_valid:
        state.add(adjacent_stone)

    same_size_candidate = StonePlacement(
        placement_id=3,
        stone_name="2x3",
        rectangle=GridRectangle(
            x=6,
            y=7,
            width=4,
            height=6,
        ),
        rotated=False,
    )

    third_result = engine.validate(
        same_size_candidate,
        state,
    )

    print("\nSame-size adjacent stone:")
    print("Valid:", third_result.is_valid)

    for issue in third_result.issues:
        print(
            issue.severity.value,
            issue.code.value,
            issue.message,
        )

    outside_candidate = StonePlacement(
        placement_id=4,
        stone_name="2x3",
        rectangle=GridRectangle(
            x=22,
            y=18,
            width=4,
            height=6,
        ),
        rotated=False,
    )

    fourth_result = engine.validate(
        outside_candidate,
        state,
    )

    print("\nOutside stone:")
    print("Valid:", fourth_result.is_valid)

    for issue in fourth_result.issues:
        print(
            issue.severity.value,
            issue.code.value,
            issue.message,
        )

    complete_result = (
        engine.validate_complete_layout(
            state
        )
    )

    print("\nCurrent layout validation:")
    print("Valid:", complete_result.is_valid)
    print(
        "Issue count:",
        len(complete_result.issues),
    )
