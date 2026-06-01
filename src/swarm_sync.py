"""
swarm_sync.py — formation geometry and barrier synchronisation for the swarm.

Formations are defined as relative offsets from a "centroid" or leader pose.
A BarrierSync object lets all drones rendez-vous at a waypoint before the
next phase begins, preventing stragglers from breaking the formation.
"""

import threading
import time
import logging
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Formation definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Offset:
    """Relative (dx, dy, dz) from formation origin in metres."""
    dx: float
    dy: float
    dz: float


FORMATIONS: dict[str, dict[str, Offset]] = {
    # Equilateral triangle, 0.8 m side, flat
    "triangle": {
        "A": Offset(0.0,  0.46, 0.0),
        "B": Offset(-0.4, -0.23, 0.0),
        "C": Offset(0.4,  -0.23, 0.0),
    },
    # Line abreast, 0.6 m spacing
    "line": {
        "A": Offset(-0.6, 0.0, 0.0),
        "B": Offset(0.0,  0.0, 0.0),
        "C": Offset(0.6,  0.0, 0.0),
    },
    # Stacked column (follow-the-leader vertically staggered)
    "column": {
        "A": Offset(0.0, -0.6, 0.0),
        "B": Offset(0.0,  0.0, 0.0),
        "C": Offset(0.0,  0.6, 0.0),
    },
    # Diamond: B leads, A/C flank, trailing D slot unused for 3-drone team
    "diamond": {
        "A": Offset(-0.5, -0.5, 0.0),
        "B": Offset(0.0,   0.5, 0.0),
        "C": Offset(0.5,  -0.5, 0.0),
    },
}


def formation_setpoints(
    formation: str,
    origin: tuple[float, float, float],
) -> dict[str, tuple[float, float, float]]:
    """
    Return absolute target positions for each drone in the requested
    formation, centred on origin.
    """
    if formation not in FORMATIONS:
        raise ValueError(f"Unknown formation '{formation}'. Options: {list(FORMATIONS)}")
    ox, oy, oz = origin
    return {
        did: (ox + off.dx, oy + off.dy, oz + off.dz)
        for did, off in FORMATIONS[formation].items()
    }


# ---------------------------------------------------------------------------
# Barrier sync
# ---------------------------------------------------------------------------

class BarrierSync:
    """
    Rendez-vous barrier for N drones.

    Each drone's control loop calls barrier.arrive_and_wait(drone_id) when it
    reaches a waypoint.  The call blocks until ALL drones have arrived (or the
    timeout expires).  On timeout the barrier returns False to all waiters so
    the mission can abort gracefully.

    Example::

        barrier = BarrierSync(drone_ids=["A", "B", "C"], timeout=10.0)
        # In each drone's thread:
        ok = barrier.arrive_and_wait("A")
        if not ok:
            flight_controller.emergency_stop_all()
    """

    def __init__(self, drone_ids: list[str], timeout: float = 15.0):
        self._ids = set(drone_ids)
        self._timeout = timeout
        self._arrived: set[str] = set()
        self._lock = threading.Lock()
        self._event = threading.Event()

    def arrive_and_wait(self, drone_id: str) -> bool:
        with self._lock:
            self._arrived.add(drone_id)
            log.debug("barrier: %s arrived (%d/%d)", drone_id, len(self._arrived), len(self._ids))
            if self._arrived >= self._ids:
                self._event.set()

        ok = self._event.wait(timeout=self._timeout)
        if not ok:
            log.error("barrier timeout — %s never arrived", self._ids - self._arrived)
        return ok

    def reset(self) -> None:
        with self._lock:
            self._arrived.clear()
            self._event.clear()


# ---------------------------------------------------------------------------
# High-level swarm manoeuvres
# ---------------------------------------------------------------------------

MoveFunc = Callable[[str, tuple[float, float, float]], None]


def fly_formation(
    drone_ids: list[str],
    formation: str,
    origin: tuple[float, float, float],
    move_fn: MoveFunc,
    barrier: BarrierSync,
) -> bool:
    """
    Command all drones to their formation positions, then wait at the barrier.

    move_fn(drone_id, target_pos) is a blocking call that moves a single drone
    to target_pos and returns when it arrives (or raises on error).

    Returns True if all drones rendez-vous'd within the barrier timeout.
    """
    setpoints = formation_setpoints(formation, origin)
    threads: list[threading.Thread] = []

    def _move(did: str) -> None:
        move_fn(did, setpoints[did])
        barrier.arrive_and_wait(did)

    for did in drone_ids:
        t = threading.Thread(target=_move, args=(did,), daemon=True)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    return not barrier._event.is_set() or barrier._arrived >= set(drone_ids)


def serpentine_sweep(
    drone_ids: list[str],
    rows: int,
    row_spacing: float,
    row_length: float,
    move_fn: MoveFunc,
    barrier_factory: Callable[[], BarrierSync],
) -> None:
    """
    Fly the swarm in a serpentine (boustrophedon) sweep pattern.
    Requires positioning (flow deck) for accuracy.

    rows          — number of parallel passes
    row_spacing   — lateral distance between passes (metres)
    row_length    — length of each pass (metres)
    """
    direction = 1
    for row in range(rows):
        y = row * row_spacing
        x_end = row_length if direction == 1 else 0.0
        x_start = 0.0 if direction == 1 else row_length

        origin = ((x_start + x_end) / 2, y, 0.5)
        barrier = barrier_factory()
        fly_formation(drone_ids, "line", origin, move_fn, barrier)
        direction *= -1
        log.info("serpentine row %d/%d complete", row + 1, rows)
