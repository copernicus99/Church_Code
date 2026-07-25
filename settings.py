"""
=========================================================

settings.py

Project:
    Artistic Patio Generator

Purpose:
    Loads all user settings and stone definitions.

Everything visible to the user is stored in FEET.

Everything used internally is converted one time into
HALF-FOOT GRID UNITS (integers).

=========================================================
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import List

# =========================================================
# GLOBAL CONSTANTS
# =========================================================

GRID_SIZE = 0.5

NUMBER_OF_PATTERNS = 20

ALLOW_DUPLICATES = False

PDF_FILENAME = "patio_design_patterns.pdf"

DATABASE_FILENAME = "patio_patterns.db"

STONE_LIBRARY_FILE = "stone_library.json"

# =========================================================
# STONE
# =========================================================

@dataclass(frozen=True)
class Stone:

    name: str

    width_ft: float

    height_ft: float

    width_grid: int

    height_grid: int

    allow_rotation: bool

    display_color: str


# =========================================================
# PATIO
# =========================================================

@dataclass
class Patio:

    width_ft: float

    height_ft: float

    grid_size: float = GRID_SIZE

    @property
    def area(self):

        return self.width_ft * self.height_ft

    @property
    def width_grid(self):

        return int(round(
            self.width_ft /
            self.grid_size
        ))

    @property
    def height_grid(self):

        return int(round(
            self.height_ft /
            self.grid_size
        ))


# =========================================================
# LOAD STONES
# =========================================================

def load_stones() -> List[Stone]:

    filename = Path(STONE_LIBRARY_FILE)

    with filename.open(
        "r",
        encoding="utf-8"
    ) as f:

        raw = json.load(f)

    stones=[]

    for s in raw:

        stones.append(

            Stone(

                name=s["name"],

                width_ft=s["width"],

                height_ft=s["height"],

                width_grid=int(
                    round(
                        s["width"]/GRID_SIZE
                    )
                ),

                height_grid=int(
                    round(
                        s["height"]/GRID_SIZE
                    )
                ),

                allow_rotation=s["allow_rotation"],

                display_color=s["display_color"]

            )

        )

    return stones


# =========================================================
# USER INPUT
# =========================================================

def get_patio() -> Patio:

    while True:

        try:

            width=float(
                input(
                    "Patio Width (feet): "
                )
            )

            height=float(
                input(
                    "Patio Height (feet): "
                )
            )

            if width<=0 or height<=0:

                print(
                    "Dimensions must be positive.\n"
                )

                continue

            if (
                width % GRID_SIZE !=0 or
                height % GRID_SIZE !=0
            ):

                print(
                    f"Dimensions must be "
                    f"multiples of {GRID_SIZE} feet.\n"
                )

                continue

            return Patio(
                width,
                height
            )

        except ValueError:

            print(
                "Invalid number.\n"
            )


# =========================================================
# PROGRAM SETTINGS
# =========================================================

STONE_LIBRARY = load_stones()


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    PATIO = get_patio()

    print()

    print("Patio")

    print("----------------")

    print(
        PATIO.width_ft,
        "x",
        PATIO.height_ft
    )

    print()

    print("Grid")

    print("----------------")

    print(
        PATIO.width_grid,
        "x",
        PATIO.height_grid
    )

    print()

    print("Stone Library")

    print("----------------")

    for s in STONE_LIBRARY:

        print(
            f"{s.name:10}"
            f"{s.width_ft:4.1f} x {s.height_ft:<4.1f}"
            f" -> "
            f"{s.width_grid} x {s.height_grid}"
        )
