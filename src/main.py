"""
main.py — competition-day entry point.

Usage:
    python3 main.py --check             # network preflight only
    python3 main.py --positioning       # full mission with flow deck
    python3 main.py                     # full mission without flow deck (hops)

Ctrl-C at ANY point triggers an immediate emergency stop on all drones.
"""

import argparse
import logging
import signal
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("main")

DRONE_IDS = ["A", "B", "C"]
FLIGHT_HEIGHT = 1.0       # metres — raise to 1.5 if ceiling allows
FOLLOW_DURATION = 60.0    # seconds of leader-follow in Stage 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Swarm Logic Drone — Competition Entry")
    p.add_argument("--check", action="store_true", help="Network preflight check only")
    p.add_argument("--positioning", action="store_true",
                   help="Enable position-hold via optical-flow / ToF deck")
    return p.parse_args()


def preflight(args: argparse.Namespace) -> bool:
    from esp_drone_backend import preflight_check
    log.info("Running preflight ping check...")
    ok = preflight_check(DRONE_IDS)
    if ok:
        log.info("All drones reachable — preflight PASSED")
    else:
        log.error("One or more drones unreachable — preflight FAILED")
    return ok


def build_fleet(positioning: bool):
    from esp_drone_backend import EspDroneBackend
    from flight_control import FlightController

    drones = {
        did: EspDroneBackend(did, positioning=positioning)
        for did in DRONE_IDS
    }
    return FlightController(drones)


def run_stage1(fc, positioning: bool) -> None:
    """Stage 1: takeoff, formation flying, serpentine sweep, land."""
    from swarm_sync import BarrierSync, fly_formation, serpentine_sweep
    import threading

    def _move_to(drone_id: str, target: tuple) -> None:
        drone = fc.drones[drone_id]
        SPEED = 0.4
        TOLERANCE = 0.08
        for _ in range(500):
            pos = drone.get_position()
            delta = [target[i] - pos[i] for i in range(3)]
            dist = sum(d ** 2 for d in delta) ** 0.5
            if dist < TOLERANCE:
                drone.set_velocity(0, 0, 0)
                return
            scale = SPEED / dist
            drone.set_velocity(delta[0] * scale, delta[1] * scale, delta[2] * scale)
            time.sleep(0.02)
        drone.set_velocity(0, 0, 0)

    log.info("Stage 1 — takeoff")
    fc.takeoff_all(height=FLIGHT_HEIGHT)
    time.sleep(2.0)

    log.info("Stage 1 — triangle formation")
    barrier = BarrierSync(DRONE_IDS, timeout=20.0)
    fly_formation(
        drone_ids=DRONE_IDS,
        formation="triangle",
        origin=(0.0, 0.0, FLIGHT_HEIGHT),
        move_fn=_move_to,
        barrier=barrier,
    )
    time.sleep(1.0)

    if positioning:
        log.info("Stage 1 — serpentine sweep (flow deck active)")
        serpentine_sweep(
            drone_ids=DRONE_IDS,
            rows=4,
            row_spacing=1.2,
            row_length=4.0,
            move_fn=_move_to,
            barrier_factory=lambda: BarrierSync(DRONE_IDS, timeout=25.0),
        )
    else:
        log.info("Stage 1 — skipping serpentine (no flow deck)")

    log.info("Stage 1 — landing")
    fc.land_all()


def run_stage2(fc) -> None:
    """Stage 2: detect and follow the DJI Neo 2 leader drone."""
    import object_detect as od
    import leader_follow as lf

    use_aruco = od.USE_ARUCO
    log.info("Stage 2 — leader follow (%s)", "ArUco" if use_aruco else "object-detect AI")

    if use_aruco:
        cfg = lf.CameraConfig()
        tracker = lf.ArUcoTracker(cfg)
        source = lf.VideoSource(source=0)
    else:
        detector = od.LeaderDetector(camera_index=0)
        detector.start()

    fc.takeoff_all(height=FLIGHT_HEIGHT)
    t_start = time.time()

    try:
        while time.time() - t_start < FOLLOW_DURATION:
            if use_aruco:
                frame = source.read()
                if frame is None:
                    continue
                pose = tracker.process_frame(frame)
                if pose is None:
                    continue
                # Simple proportional follow: keep the leader ~1.0 m ahead
                err_x = pose.x
                err_z = pose.z - 1.0
                vx = float(max(-0.3, min(0.3, 0.4 * err_x)))
                vy = float(max(-0.3, min(0.3, 0.4 * err_z)))
            else:
                with detector.state.lock:
                    det = detector.state.latest
                if det is None:
                    time.sleep(0.05)
                    continue
                # Pixel-error follow: centre = stay behind leader
                frame_w = 640
                err_px = det.x - frame_w / 2
                vx = float(max(-0.3, min(0.3, err_px / frame_w)))
                vy = 0.2   # constant forward crawl

            for drone in fc.drones.values():
                drone.set_velocity(vx, vy, 0.0)
            time.sleep(0.05)

    finally:
        if not use_aruco:
            detector.stop()
        for drone in fc.drones.values():
            drone.set_velocity(0, 0, 0)

    log.info("Stage 2 — landing")
    fc.land_all()


def main() -> None:
    args = parse_args()

    if not preflight(args):
        sys.exit(1)

    if args.check:
        log.info("--check mode: exiting after preflight")
        sys.exit(0)

    fc = build_fleet(positioning=args.positioning)

    def _estop(sig, frame):
        log.warning("Ctrl-C — EMERGENCY STOP ALL DRONES")
        fc.emergency_stop_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, _estop)

    try:
        run_stage1(fc, positioning=args.positioning)
        run_stage2(fc)
    except Exception:
        log.exception("Mission aborted — emergency stopping")
        fc.emergency_stop_all()
        sys.exit(1)

    log.info("Mission complete.")


if __name__ == "__main__":
    main()
