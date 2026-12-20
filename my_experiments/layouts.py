"""
Exact 1-indexed RMFS discrete grid layouts matching Fig. 3 and Table 3 of the manuscript.
Coordinates are (row, col) with row in 1..H and col in 1..W.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class LayoutSpec:
    name: str
    layout_type: str
    W: int
    H: int
    stations: Tuple[Tuple[int, int], ...]
    picks: Tuple[Tuple[int, int], ...]
    obs_track: Tuple[Tuple[int, int], ...]
    obs_track_2: Tuple[Tuple[int, int], ...] = ()
    blockage_slots: Tuple[Tuple[Tuple[int, int], ...], ...] = ()
    bottleneck_slots: Tuple[Tuple[Tuple[int, int], ...], ...] = ()

    @property
    def num_stations(self) -> int:
        return len(self.stations)

    @property
    def g_max(self) -> int:
        return self.W + self.H


def _build_layout1() -> LayoutSpec:
    # W=13, H=13, 3x3 blocks of 2x3 stations -> 54 stations
    W, H = 13, 13
    stations: Set[Tuple[int, int]] = set()
    for r0 in (2, 5, 8):
        for dr in (0, 1):
            for c0 in (2, 6, 10):
                for dc in range(3):
                    stations.add((r0 + dr, c0 + dc))
    assert len(stations) == 54, f"Layout-1 expected 54 stations, got {len(stations)}"
    picks = ((12, 4), (12, 10))
    obs_track = tuple((11, c) for c in range(3, 12))
    return LayoutSpec(
        name="Layout-1",
        layout_type="Rectangular",
        W=W,
        H=H,
        stations=tuple(sorted(stations)),
        picks=picks,
        obs_track=obs_track,
    )


def _build_layout2() -> LayoutSpec:
    # W=16, H=16, 4x3 blocks of 2x4 stations -> 96 stations
    W, H = 16, 16
    stations: Set[Tuple[int, int]] = set()
    for r0 in (2, 5, 8, 11):
        for dr in (0, 1):
            for c0 in (2, 7, 12):
                for dc in range(4):
                    stations.add((r0 + dr, c0 + dc))
    assert len(stations) == 96, f"Layout-2 expected 96 stations, got {len(stations)}"
    picks = ((15, 5), (15, 12))
    obs_track = tuple((14, c) for c in range(4, 14))
    obs_track_2 = tuple((7, c) for c in range(2, 16))
    blockage_slots = (
        ((5, 6), (6, 6)),
        ((8, 6), (9, 6)),
        ((11, 6), (12, 6)),
        ((5, 11), (6, 11)),
        ((8, 11), (9, 11)),
        ((11, 11), (12, 11)),
    )
    bottleneck_slots = tuple(
        ((r, c), (r + 1, c))
        for r in (2, 5, 8, 11)
        for c in (1, 6, 11, 16)
    )
    return LayoutSpec(
        name="Layout-2",
        layout_type="Rectangular",
        W=W,
        H=H,
        stations=tuple(sorted(stations)),
        picks=picks,
        obs_track=obs_track,
        obs_track_2=obs_track_2,
        blockage_slots=blockage_slots,
        bottleneck_slots=bottleneck_slots,
    )


def _build_layout3() -> LayoutSpec:
    # W=19, H=16, symmetric fishbone around center col 10 -> 100 stations
    W, H = 19, 16
    left_rows = {
        2: list(range(2, 10)),
        3: list(range(2, 9)),
        5: list(range(2, 7)),
        6: list(range(2, 6)),
        7: [8, 9],
        8: [2, 3, 6, 8, 9],
        9: [2, 5, 6, 8, 9],
        10: [5, 6, 8, 9],
        11: [3, 5, 6, 8, 9],
        12: [3, 5, 6, 8, 9],
    }
    stations: Set[Tuple[int, int]] = set()
    for r, cols in left_rows.items():
        for c in cols:
            stations.add((r, c))
            stations.add((r, 20 - c))
    assert len(stations) == 100, f"Layout-3 expected 100 stations, got {len(stations)}"
    picks = ((15, 5), (15, 15))
    obs_track = tuple((14, c) for c in range(4, 17))
    return LayoutSpec(
        name="Layout-3",
        layout_type="Fishbone",
        W=W,
        H=H,
        stations=tuple(sorted(stations)),
        picks=picks,
        obs_track=obs_track,
    )


def _build_layout4() -> LayoutSpec:
    # W=19, H=19, 5x3 blocks of 2x5 stations -> 150 stations
    W, H = 19, 19
    stations: Set[Tuple[int, int]] = set()
    for r0 in (2, 5, 8, 11, 14):
        for dr in (0, 1):
            for c0 in (2, 8, 14):
                for dc in range(5):
                    stations.add((r0 + dr, c0 + dc))
    assert len(stations) == 150, f"Layout-4 expected 150 stations, got {len(stations)}"
    picks = ((18, 6), (18, 14))
    obs_track = tuple((17, c) for c in range(5, 16))
    return LayoutSpec(
        name="Layout-4",
        layout_type="Rectangular",
        W=W,
        H=H,
        stations=tuple(sorted(stations)),
        picks=picks,
        obs_track=obs_track,
    )


def _build_layout5() -> LayoutSpec:
    # W=23, H=18, symmetric fishbone around center col 12 -> 156 stations
    W, H = 23, 18
    left_rows = {
        2: list(range(2, 12)),
        3: list(range(2, 11)),
        5: list(range(2, 10)) + [11],
        6: list(range(2, 9)) + [11],
        7: [11],
        8: list(range(2, 7)) + [10, 11],
        9: list(range(2, 6)) + [8, 10, 11],
        10: [7, 8, 10, 11],
        11: [5, 7, 8, 10, 11],
        12: [4, 5, 7, 8, 10, 11],
        13: [4, 5, 7, 8, 10, 11],
        14: [4, 5, 7, 8, 10, 11],
    }
    stations: Set[Tuple[int, int]] = set()
    for r, cols in left_rows.items():
        for c in cols:
            stations.add((r, c))
            stations.add((r, 24 - c))
    assert len(stations) == 156, f"Layout-5 expected 156 stations, got {len(stations)}"
    picks = ((17, 6), (17, 18))
    obs_track = tuple((16, c) for c in range(5, 20))
    blockage_slots = (
        ((4, 10), (4, 11)),
        ((4, 13), (4, 14)),
        ((5, 12), (6, 12)),
        ((7, 8), (8, 8)),
        ((7, 16), (8, 16)),
        ((9, 6), (10, 6)),
        ((9, 18), (10, 18)),
    )
    return LayoutSpec(
        name="Layout-5",
        layout_type="Fishbone",
        W=W,
        H=H,
        stations=tuple(sorted(stations)),
        picks=picks,
        obs_track=obs_track,
        blockage_slots=blockage_slots,
    )


LAYOUT_BUILDERS: Dict[str, callable] = {
    "Layout-1": _build_layout1,
    "Layout-2": _build_layout2,
    "Layout-3": _build_layout3,
    "Layout-4": _build_layout4,
    "Layout-5": _build_layout5,
}


def get_layout(name: str) -> LayoutSpec:
    if name not in LAYOUT_BUILDERS:
        raise ValueError(f"Unknown layout: {name}. Available: {list(LAYOUT_BUILDERS)}")
    return LAYOUT_BUILDERS[name]()
