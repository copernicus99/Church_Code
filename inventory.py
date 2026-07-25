"""
=========================================================
inventory.py

Project:
    Artistic Patio Generator

Purpose:
    Manage the available stone types and quantities.

Responsibilities:
    - Store inventory quantities.
    - Track stones used during pattern generation.
    - Return stones during recursive backtracking.
    - Provide valid rotated orientations.
    - Calculate available stone areas.
    - Support unlimited or limited quantities.

Stone dimensions are displayed in feet but processed
internally as integer half-foot grid units.

=========================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from settings import GRID_SIZE, STONE_LIBRARY, Stone


# =========================================================
# Type aliases
# =========================================================

GridDimensions = Tuple[int, int]
FeetDimensions = Tuple[float, float]


# =========================================================
# Exceptions
# =========================================================

class InventoryError(Exception):
    """Base exception for stone-inventory errors."""


class UnknownStoneError(InventoryError):
    """Raised when a requested stone name does not exist."""


class StoneUnavailableError(InventoryError):
    """Raised when no remaining stones of a requested type are available."""


class InvalidQuantityError(InventoryError):
    """Raised when an inventory quantity is invalid."""


# =========================================================
# Oriented stone
# =========================================================

@dataclass(frozen=True)
class StoneOrientation:
    """
    One permitted orientation of a stone.

    The original Stone object describes the stone type.
    This class describes how that stone is oriented for a
    particular placement.

    Example:
        A 2 x 3 stone may have these orientations:

            2 x 3 feet
            3 x 2 feet

        Internally, those become:

            4 x 6 grid units
            6 x 4 grid units
    """

    stone: Stone
    width_grid: int
    height_grid: int
    rotated: bool = False

    @property
    def width_ft(self) -> float:
        """Return the oriented width in feet."""
        return self.width_grid * GRID_SIZE

    @property
    def height_ft(self) -> float:
        """Return the oriented height in feet."""
        return self.height_grid * GRID_SIZE

    @property
    def area_grid(self) -> int:
        """Return the stone area in square grid cells."""
        return self.width_grid * self.height_grid

    @property
    def area_sq_ft(self) -> float:
        """Return the stone area in square feet."""
        return self.width_ft * self.height_ft

    @property
    def dimensions_grid(self) -> GridDimensions:
        """Return width and height in internal grid units."""
        return self.width_grid, self.height_grid

    @property
    def dimensions_ft(self) -> FeetDimensions:
        """Return width and height in feet."""
        return self.width_ft, self.height_ft

    @property
    def orientation_label(self) -> str:
        """Return a human-readable orientation label."""
        return (
            f"{format_dimension(self.width_ft)}"
            f"x{format_dimension(self.height_ft)}"
        )


# =========================================================
# Inventory entry
# =========================================================

@dataclass
class InventoryEntry:
    """
    Tracks the quantity of one stone type.

    limit:
        None means an unlimited supply.

    used:
        Number currently committed to the active layout.
    """

    stone: Stone
    limit: Optional[int] = None
    used: int = 0

    def __post_init__(self) -> None:
        if self.limit is not None:
            validate_quantity(self.limit, "limit")

        validate_quantity(self.used, "used")

        if self.limit is not None and self.used > self.limit:
            raise InvalidQuantityError(
                f"Used quantity for {self.stone.name} cannot exceed "
                f"its inventory limit."
            )

    @property
    def is_unlimited(self) -> bool:
        """Return True when this stone has no quantity limit."""
        return self.limit is None

    @property
    def remaining(self) -> float:
        """
        Return the remaining quantity.

        Unlimited entries return math.inf.
        """
        if self.limit is None:
            return inf

        return self.limit - self.used

    @property
    def is_available(self) -> bool:
        """Return whether at least one stone is available."""
        return self.limit is None or self.used < self.limit

    @property
    def used_area_sq_ft(self) -> float:
        """Return the total area currently used by this stone type."""
        return self.used * self.stone.width_ft * self.stone.height_ft

    @property
    def remaining_area_sq_ft(self) -> float:
        """
        Return the remaining available area.

        Unlimited entries return math.inf.
        """
        if self.limit is None:
            return inf

        stone_area = self.stone.width_ft * self.stone.height_ft
        return self.remaining * stone_area


# =========================================================
# Stone inventory
# =========================================================

class StoneInventory:
    """
    Manages stone availability during layout generation.

    By default, all stone types have unlimited availability.

    A finite inventory can be supplied as a mapping:

        {
            "1x1": 20,
            "1x1.5": 12,
            "2x3": 8
        }

    Stone types omitted from a finite-quantity mapping remain
    unlimited unless unlimited_unspecified is False.
    """

    def __init__(
        self,
        stones: Iterable[Stone],
        quantities: Optional[Mapping[str, Optional[int]]] = None,
        *,
        unlimited_unspecified: bool = True,
    ) -> None:
        stone_list = list(stones)

        if not stone_list:
            raise InventoryError("The stone library cannot be empty.")

        self._entries: Dict[str, InventoryEntry] = {}

        for stone in stone_list:
            if stone.name in self._entries:
                raise InventoryError(
                    f"Duplicate stone name in library: {stone.name}"
                )

            limit: Optional[int]

            if quantities is not None and stone.name in quantities:
                limit = quantities[stone.name]
            elif unlimited_unspecified:
                limit = None
            else:
                limit = 0

            if limit is not None:
                validate_quantity(limit, f"quantity for {stone.name}")

            self._entries[stone.name] = InventoryEntry(
                stone=stone,
                limit=limit,
            )

        if quantities:
            unknown_names = set(quantities) - set(self._entries)

            if unknown_names:
                names = ", ".join(sorted(unknown_names))
                raise UnknownStoneError(
                    f"Inventory quantities reference unknown stones: {names}"
                )

    # -----------------------------------------------------
    # Basic access
    # -----------------------------------------------------

    def __len__(self) -> int:
        """Return the number of stone types."""
        return len(self._entries)

    def __contains__(self, stone_name: str) -> bool:
        """Return whether a stone name exists."""
        return stone_name in self._entries

    def __iter__(self) -> Iterator[InventoryEntry]:
        """Iterate over inventory entries."""
        return iter(self._entries.values())

    def names(self) -> Tuple[str, ...]:
        """Return all stone names."""
        return tuple(self._entries.keys())

    def stones(self) -> Tuple[Stone, ...]:
        """Return all Stone definitions."""
        return tuple(entry.stone for entry in self._entries.values())

    def entries(self) -> Tuple[InventoryEntry, ...]:
        """Return all inventory entries."""
        return tuple(self._entries.values())

    def get_entry(self, stone_name: str) -> InventoryEntry:
        """Return the inventory entry for a stone name."""
        try:
            return self._entries[stone_name]
        except KeyError as exc:
            raise UnknownStoneError(
                f"Unknown stone type: {stone_name}"
            ) from exc

    def get_stone(self, stone_name: str) -> Stone:
        """Return the Stone definition for a stone name."""
        return self.get_entry(stone_name).stone

    # -----------------------------------------------------
    # Availability
    # -----------------------------------------------------

    def is_available(self, stone_name: str, quantity: int = 1) -> bool:
        """Return whether the requested quantity is available."""
        validate_positive_quantity(quantity)

        entry = self.get_entry(stone_name)

        return entry.limit is None or entry.remaining >= quantity

    def available_stones(self) -> Tuple[Stone, ...]:
        """Return all stone types with at least one available piece."""
        return tuple(
            entry.stone
            for entry in self._entries.values()
            if entry.is_available
        )

    def unavailable_stones(self) -> Tuple[Stone, ...]:
        """Return all finite stone types that have been exhausted."""
        return tuple(
            entry.stone
            for entry in self._entries.values()
            if not entry.is_available
        )

    # -----------------------------------------------------
    # Use and release
    # -----------------------------------------------------

    def use(self, stone_name: str, quantity: int = 1) -> None:
        """
        Commit stones to the current layout.

        Called when the placement engine successfully places
        one or more stones.
        """
        validate_positive_quantity(quantity)

        entry = self.get_entry(stone_name)

        if not self.is_available(stone_name, quantity):
            raise StoneUnavailableError(
                f"Requested {quantity} stone(s) of type {stone_name}, "
                f"but only {int(entry.remaining)} remain."
            )

        entry.used += quantity

    def release(self, stone_name: str, quantity: int = 1) -> None:
        """
        Return stones to inventory.

        Called when recursive backtracking removes a placement.
        """
        validate_positive_quantity(quantity)

        entry = self.get_entry(stone_name)

        if quantity > entry.used:
            raise InventoryError(
                f"Cannot release {quantity} stone(s) of type "
                f"{stone_name}; only {entry.used} are currently used."
            )

        entry.used -= quantity

    def reset(self) -> None:
        """Return all used stones to inventory."""
        for entry in self._entries.values():
            entry.used = 0

    # -----------------------------------------------------
    # Quantity configuration
    # -----------------------------------------------------

    def set_limit(
        self,
        stone_name: str,
        quantity: Optional[int],
    ) -> None:
        """
        Change the inventory limit for a stone type.

        Pass None for unlimited availability.
        """
        entry = self.get_entry(stone_name)

        if quantity is not None:
            validate_quantity(quantity, "quantity")

            if quantity < entry.used:
                raise InvalidQuantityError(
                    f"The new limit for {stone_name} cannot be below "
                    f"the currently used quantity of {entry.used}."
                )

        entry.limit = quantity

    def make_unlimited(self, stone_name: str) -> None:
        """Set one stone type to unlimited availability."""
        self.set_limit(stone_name, None)

    def make_all_unlimited(self) -> None:
        """Set every stone type to unlimited availability."""
        for entry in self._entries.values():
            entry.limit = None

    # -----------------------------------------------------
    # Orientations
    # -----------------------------------------------------

    def orientations_for(
        self,
        stone_or_name: Stone | str,
        *,
        allow_rotation: bool = True,
    ) -> Tuple[StoneOrientation, ...]:
        """
        Return every valid orientation for a stone.

        Squares return only one orientation. Rectangular stones
        return two orientations when rotation is permitted.
        """
        stone = (
            self.get_stone(stone_or_name)
            if isinstance(stone_or_name, str)
            else stone_or_name
        )

        orientations = [
            StoneOrientation(
                stone=stone,
                width_grid=stone.width_grid,
                height_grid=stone.height_grid,
                rotated=False,
            )
        ]

        can_rotate = (
            allow_rotation
            and stone.allow_rotation
            and stone.width_grid != stone.height_grid
        )

        if can_rotate:
            orientations.append(
                StoneOrientation(
                    stone=stone,
                    width_grid=stone.height_grid,
                    height_grid=stone.width_grid,
                    rotated=True,
                )
            )

        return tuple(orientations)

    def available_orientations(
        self,
        *,
        allow_rotation: bool = True,
    ) -> Tuple[StoneOrientation, ...]:
        """Return all orientations of currently available stones."""
        result: List[StoneOrientation] = []

        for stone in self.available_stones():
            result.extend(
                self.orientations_for(
                    stone,
                    allow_rotation=allow_rotation,
                )
            )

        return tuple(result)

    # -----------------------------------------------------
    # Sorting helpers
    # -----------------------------------------------------

    def stones_largest_first(
        self,
        *,
        available_only: bool = True,
    ) -> Tuple[Stone, ...]:
        """
        Return stones sorted from largest area to smallest.

        Larger stones are placed near the patio center by later
        center-out placement modules.
        """
        source = (
            self.available_stones()
            if available_only
            else self.stones()
        )

        return tuple(
            sorted(
                source,
                key=lambda stone: (
                    stone.width_grid * stone.height_grid,
                    max(stone.width_grid, stone.height_grid),
                    min(stone.width_grid, stone.height_grid),
                ),
                reverse=True,
            )
        )

    def stones_smallest_first(
        self,
        *,
        available_only: bool = True,
    ) -> Tuple[Stone, ...]:
        """Return stones sorted from smallest area to largest."""
        return tuple(
            reversed(
                self.stones_largest_first(
                    available_only=available_only
                )
            )
        )

    # -----------------------------------------------------
    # Area calculations
    # -----------------------------------------------------

    @property
    def total_used_count(self) -> int:
        """Return the total number of stones currently used."""
        return sum(entry.used for entry in self._entries.values())

    @property
    def total_used_area_sq_ft(self) -> float:
        """Return the total patio area covered by used stones."""
        return sum(
            entry.used_area_sq_ft
            for entry in self._entries.values()
        )

    @property
    def total_available_area_sq_ft(self) -> float:
        """
        Return all finite remaining inventory area.

        Returns math.inf when any stone type is unlimited.
        """
        if any(entry.is_unlimited for entry in self._entries.values()):
            return inf

        return sum(
            entry.remaining_area_sq_ft
            for entry in self._entries.values()
        )

    # -----------------------------------------------------
    # Copying and reporting
    # -----------------------------------------------------

    def clone(self) -> StoneInventory:
        """
        Return an independent copy of the inventory.

        Useful when separate candidate patio layouts are generated
        concurrently or compared by the optimizer.
        """
        quantities = {
            name: entry.limit
            for name, entry in self._entries.items()
        }

        copied = StoneInventory(
            stones=self.stones(),
            quantities=quantities,
        )

        for name, entry in self._entries.items():
            copied._entries[name].used = entry.used

        return copied

    def usage_snapshot(self) -> Dict[str, Dict[str, Optional[int]]]:
        """Return inventory usage as serializable dictionary data."""
        snapshot: Dict[str, Dict[str, Optional[int]]] = {}

        for name, entry in self._entries.items():
            remaining = (
                None
                if entry.is_unlimited
                else int(entry.remaining)
            )

            snapshot[name] = {
                "limit": entry.limit,
                "used": entry.used,
                "remaining": remaining,
            }

        return snapshot

    def print_summary(self) -> None:
        """Print a formatted inventory summary."""
        print("\nStone Inventory")
        print("-" * 66)
        print(
            f"{'Stone':<12}"
            f"{'Size (ft)':<14}"
            f"{'Grid':<10}"
            f"{'Limit':<12}"
            f"{'Used':<8}"
            f"{'Remaining':<10}"
        )
        print("-" * 66)

        for entry in self._entries.values():
            stone = entry.stone

            limit_text = (
                "Unlimited"
                if entry.limit is None
                else str(entry.limit)
            )

            remaining_text = (
                "Unlimited"
                if entry.limit is None
                else str(int(entry.remaining))
            )

            size_text = (
                f"{format_dimension(stone.width_ft)}"
                f"x{format_dimension(stone.height_ft)}"
            )

            grid_text = (
                f"{stone.width_grid}"
                f"x{stone.height_grid}"
            )

            print(
                f"{stone.name:<12}"
                f"{size_text:<14}"
                f"{grid_text:<10}"
                f"{limit_text:<12}"
                f"{entry.used:<8}"
                f"{remaining_text:<10}"
            )

        print("-" * 66)
        print(
            f"Used stones: {self.total_used_count} | "
            f"Covered area: {self.total_used_area_sq_ft:.2f} sq ft"
        )


# =========================================================
# Factory functions
# =========================================================

def create_default_inventory() -> StoneInventory:
    """
    Create an inventory containing all twelve stone sizes.

    Every stone type has unlimited availability.
    """
    return StoneInventory(
        stones=STONE_LIBRARY,
        quantities=None,
        unlimited_unspecified=True,
    )


def create_limited_inventory(
    quantities: Mapping[str, int],
    *,
    omitted_stones_are_unlimited: bool = False,
) -> StoneInventory:
    """
    Create an inventory with specified quantities.

    Example:

        inventory = create_limited_inventory(
            {
                "1x1": 20,
                "1x1.5": 12,
                "1x2": 10,
                "2x3": 6,
            }
        )

    By default, omitted stone types receive a quantity of zero.
    Set omitted_stones_are_unlimited=True to make omitted types
    unlimited instead.
    """
    return StoneInventory(
        stones=STONE_LIBRARY,
        quantities=quantities,
        unlimited_unspecified=omitted_stones_are_unlimited,
    )


# =========================================================
# Utility functions
# =========================================================

def validate_quantity(quantity: int, label: str = "quantity") -> None:
    """Validate a nonnegative integer quantity."""
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        raise InvalidQuantityError(
            f"{label.capitalize()} must be an integer."
        )

    if quantity < 0:
        raise InvalidQuantityError(
            f"{label.capitalize()} cannot be negative."
        )


def validate_positive_quantity(quantity: int) -> None:
    """Validate a strictly positive integer quantity."""
    validate_quantity(quantity)

    if quantity == 0:
        raise InvalidQuantityError(
            "Quantity must be greater than zero."
        )


def format_dimension(value: float) -> str:
    """
    Format a dimension without unnecessary trailing zeroes.

    Examples:
        1.0 -> "1"
        1.5 -> "1.5"
        2.0 -> "2"
    """
    if value.is_integer():
        return str(int(value))

    return str(value)


# =========================================================
# Module test
# =========================================================

if __name__ == "__main__":
    inventory = create_default_inventory()

    inventory.print_summary()

    print("\nOrientation Test")
    print("-" * 40)

    for stone in inventory.stones_largest_first():
        orientations = inventory.orientations_for(stone)

        orientation_text = ", ".join(
            orientation.orientation_label
            for orientation in orientations
        )

        print(
            f"{stone.name:<10}: {orientation_text}"
        )

    print("\nBacktracking Inventory Test")
    print("-" * 40)

    inventory.use("2x3")
    inventory.use("2x3")
    inventory.use("1x1")

    print(
        f"After placement: "
        f"{inventory.total_used_count} stones, "
        f"{inventory.total_used_area_sq_ft:.2f} sq ft"
    )

    inventory.release("2x3")

    print(
        f"After backtracking: "
        f"{inventory.total_used_count} stones, "
        f"{inventory.total_used_area_sq_ft:.2f} sq ft"
    )
