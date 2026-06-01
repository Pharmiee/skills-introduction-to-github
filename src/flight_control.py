"""
flight_control.py — simulation backend, coordinated landing, and E-STOP.

Backends (SimBackend, CrazyflieBackend, EspDroneBackend) all implement the
same DroneBackend interface so the rest of the stack is hardware-agnostic.
"""

import threading
import time
import logging
from abc import ABC, abstractmethod

log = logging.getLogger(__name__)


class DroneBackend(ABC):
    """Common interface every backend must satisfy."""

    @abstractmethod
    def takeoff(self, height: float = 0.5) -> None: ...

    @abstractmethod
    def land(self) -> None: ...

    @abstractmethod
    def set_velocity(self, vx: float, vy: float, vz: float, yaw: float = 0.0) -> None: ...

    @abstractmethod
    def get_position(self) -> tuple[float, float, float]:
        """Return (x, y, z) in metres, drone-local frame."""

    @abstractmethod
    def emergency_stop(self) -> None: ...

    @abstractmethod
    def is_connected(self) -> bool: ...


class SimDrone(DroneBackend):
    """
    Single simulated drone.  State is updated by integrating velocity
    commands at TICK_HZ.  Matches the real backend API so test_harness.py
    runs without any hardware.
    """

    TICK_HZ = 50

    def __init__(self, drone_id: str, start_pos: tuple[float, float, float] = (0, 0, 0)):
        self.drone_id = drone_id
        self._pos = list(start_pos)
        self._vel = [0.0, 0.0, 0.0]
        self._yaw = 0.0
        self._flying = False
        self._stopped = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._physics_loop, daemon=True)
        self._thread.start()

    # --- DroneBackend interface ---

    def takeoff(self, height: float = 0.5) -> None:
        with self._lock:
            self._flying = True
            self._pos[2] = height
        log.info("[%s] takeoff -> z=%.2f", self.drone_id, height)

    def land(self) -> None:
        log.info("[%s] landing", self.drone_id)
        with self._lock:
            self._vel = [0.0, 0.0, 0.0]
        # Descend at 0.2 m/s until z ≈ 0
        while True:
            with self._lock:
                if self._pos[2] <= 0.02:
                    self._pos[2] = 0.0
                    self._flying = False
                    break
                self._pos[2] = max(0.0, self._pos[2] - 0.2 / self.TICK_HZ)
            time.sleep(1 / self.TICK_HZ)

    def set_velocity(self, vx: float, vy: float, vz: float, yaw: float = 0.0) -> None:
        with self._lock:
            if self._flying and not self._stopped:
                self._vel = [vx, vy, vz]
                self._yaw = yaw

    def get_position(self) -> tuple[float, float, float]:
        with self._lock:
            return tuple(self._pos)

    def emergency_stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._vel = [0.0, 0.0, 0.0]
            self._flying = False
        log.warning("[%s] EMERGENCY STOP", self.drone_id)

    def is_connected(self) -> bool:
        return not self._stopped

    # --- internal ---

    def _physics_loop(self) -> None:
        dt = 1 / self.TICK_HZ
        while not self._stopped:
            with self._lock:
                if self._flying:
                    for i in range(3):
                        self._pos[i] += self._vel[i] * dt
                    self._pos[2] = max(0.0, self._pos[2])
            time.sleep(dt)


class FlightController:
    """
    Manages a fleet of backends, provides coordinated takeoff/land and E-STOP.

    Usage:
        fc = FlightController({"A": drone_a, "B": drone_b, "C": drone_c})
        fc.takeoff_all()
        ...
        fc.land_all()
    """

    def __init__(self, drones: dict[str, DroneBackend]):
        self.drones = drones
        self._estop_event = threading.Event()

    # --- fleet ops ---

    def takeoff_all(self, height: float = 0.5) -> None:
        threads = [
            threading.Thread(target=d.takeoff, args=(height,), daemon=True)
            for d in self.drones.values()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def land_all(self) -> None:
        threads = [
            threading.Thread(target=d.land, daemon=True)
            for d in self.drones.values()
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def emergency_stop_all(self) -> None:
        self._estop_event.set()
        for d in self.drones.values():
            d.emergency_stop()
        log.warning("E-STOP: all drones halted")

    def all_connected(self) -> bool:
        return all(d.is_connected() for d in self.drones.values())

    @property
    def estop_triggered(self) -> bool:
        return self._estop_event.is_set()


def build_sim_fleet(count: int = 3, spacing: float = 0.5) -> FlightController:
    """Convenience factory for test_harness.py."""
    drones = {
        chr(65 + i): SimDrone(chr(65 + i), start_pos=(i * spacing, 0.0, 0.0))
        for i in range(count)
    }
    return FlightController(drones)
