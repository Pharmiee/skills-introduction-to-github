"""
test_harness.py — full-mission simulation (no hardware required).

Run with:
    cd src && python3 test_harness.py

Simulates the competition mission using SimDrone backends:
  Phase 1: takeoff + triangle formation
  Phase 2: serpentine sweep
  Phase 3: follow simulated leader
  Phase 4: coordinated landing
"""

import logging
import signal
import sys
import time

from flight_control import build_sim_fleet, FlightController
from swarm_sync import (
    BarrierSync,
    fly_formation,
    serpentine_sweep,
    formation_setpoints,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("test_harness")

DRONE_IDS = ["A", "B", "C"]
FLIGHT_HEIGHT = 0.5   # metres (sim)
SERPENTINE_ROWS = 4
ROW_SPACING = 1.0
ROW_LENGTH = 3.0


def _move_drone_to(fc: FlightController, drone_id: str, target: tuple) -> None:
    """Blocking move: send velocity toward target until close enough."""
    drone = fc.drones[drone_id]
    SPEED = 0.3         # m/s
    TOLERANCE = 0.05    # metres

    for _ in range(200):   # max 200 ticks ≈ 4s at 50 Hz
        pos = drone.get_position()
        delta = [target[i] - pos[i] for i in range(3)]
        dist = sum(d ** 2 for d in delta) ** 0.5
        if dist < TOLERANCE:
            drone.set_velocity(0, 0, 0)
            return
        scale = SPEED / dist
        drone.set_velocity(delta[0] * scale, delta[1] * scale, delta[2] * scale)
        time.sleep(0.02)

    log.warning("[%s] did not reach target within timeout", drone_id)
    drone.set_velocity(0, 0, 0)


def run_mission(fc: FlightController) -> None:
    log.info("=== PHASE 1: Takeoff ===")
    fc.takeoff_all(height=FLIGHT_HEIGHT)
    time.sleep(1.0)

    log.info("=== PHASE 2: Triangle formation ===")
    barrier = BarrierSync(DRONE_IDS, timeout=15.0)
    fly_formation(
        drone_ids=DRONE_IDS,
        formation="triangle",
        origin=(0.0, 0.0, FLIGHT_HEIGHT),
        move_fn=lambda did, tgt: _move_drone_to(fc, did, tgt),
        barrier=barrier,
    )
    time.sleep(1.0)

    log.info("=== PHASE 3: Serpentine sweep ===")
    import threading

    def barrier_factory():
        return BarrierSync(DRONE_IDS, timeout=20.0)

    def _sim_move(drone_id, target):
        _move_drone_to(fc, drone_id, target)

    serpentine_sweep(
        drone_ids=DRONE_IDS,
        rows=SERPENTINE_ROWS,
        row_spacing=ROW_SPACING,
        row_length=ROW_LENGTH,
        move_fn=_sim_move,
        barrier_factory=barrier_factory,
    )
    time.sleep(1.0)

    log.info("=== PHASE 4: Line formation hold ===")
    barrier2 = BarrierSync(DRONE_IDS, timeout=15.0)
    fly_formation(
        drone_ids=DRONE_IDS,
        formation="line",
        origin=(0.0, 0.0, FLIGHT_HEIGHT),
        move_fn=lambda did, tgt: _move_drone_to(fc, did, tgt),
        barrier=barrier2,
    )
    time.sleep(2.0)

    log.info("=== PHASE 5: Coordinated landing ===")
    fc.land_all()
    log.info("=== MISSION COMPLETE ===")


def main() -> None:
    fc = build_sim_fleet(count=3, spacing=0.5)

    # Wire up E-STOP on Ctrl-C (Rule 7 compliance)
    def _estop(sig, frame):
        log.warning("Ctrl-C received — EMERGENCY STOP")
        fc.emergency_stop_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, _estop)

    try:
        run_mission(fc)
    except Exception as exc:
        log.exception("Mission aborted: %s", exc)
        fc.emergency_stop_all()
        sys.exit(1)


if __name__ == "__main__":
    main()
