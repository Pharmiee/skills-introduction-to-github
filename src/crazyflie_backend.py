"""
crazyflie_backend.py — hardware backend for real Crazyflie 2.x hardware.

This is the Crazyflie option (not the primary ESP-Drone target, but kept as a
fallback / development path since cflib is identical between the two).
Uses USB radio (Crazyradio PA) instead of WiFi/UDP.
"""

import logging
import time
from typing import Optional

try:
    import cflib.crtp as crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.positioning.motion_commander import MotionCommander
    HAS_CFLIB = True
except ImportError:
    HAS_CFLIB = False

from flight_control import DroneBackend

log = logging.getLogger(__name__)

# Default radio URIs — update channel/address per drone if they conflict
DRONE_URIS: dict[str, str] = {
    "A": "radio://0/80/2M/E7E7E7E701",
    "B": "radio://0/80/2M/E7E7E7E702",
    "C": "radio://0/80/2M/E7E7E7E703",
}


class CrazyflieBackend(DroneBackend):
    """
    Crazyflie 2.x backend via Crazyradio PA (USB dongle).
    API is identical to EspDroneBackend so FlightController is unaware of
    which hardware it's talking to.
    """

    def __init__(self, drone_id: str, uri: Optional[str] = None, positioning: bool = False):
        if not HAS_CFLIB:
            raise RuntimeError("cflib not installed — run: pip install cflib")

        self.drone_id = drone_id
        self._uri = uri or DRONE_URIS[drone_id]
        self._positioning = positioning

        self._cf: Optional[Crazyflie] = None
        self._scf: Optional[SyncCrazyflie] = None
        self._mc: Optional["MotionCommander"] = None
        self._pos = [0.0, 0.0, 0.0]
        self._connected = False

        crtp.init_drivers(enable_debug_driver=False)
        self._connect()

    def _connect(self) -> None:
        log.info("[%s] connecting via radio: %s", self.drone_id, self._uri)
        self._cf = Crazyflie(rw_cache="./cache")
        self._scf = SyncCrazyflie(self._uri, cf=self._cf)
        self._scf.open_link()
        self._connected = True
        self._setup_logging()
        log.info("[%s] connected", self.drone_id)

    def _setup_logging(self) -> None:
        lc = LogConfig(name="StateEst", period_in_ms=100)
        lc.add_variable("stateEstimate.x", "float")
        lc.add_variable("stateEstimate.y", "float")
        lc.add_variable("stateEstimate.z", "float")
        self._cf.log.add_config(lc)
        lc.data_received_cb.add_callback(self._on_log)
        lc.start()

    def _on_log(self, _ts, data, _lc) -> None:
        self._pos = [
            data["stateEstimate.x"],
            data["stateEstimate.y"],
            data["stateEstimate.z"],
        ]

    def takeoff(self, height: float = 0.5) -> None:
        if self._positioning:
            self._mc = MotionCommander(self._scf, default_height=height)
            self._mc.__enter__()
        else:
            self._cf.commander.send_hover_setpoint(0, 0, 0, height)
            time.sleep(2.0)
        log.info("[%s] airborne at %.2f m", self.drone_id, height)

    def land(self) -> None:
        log.info("[%s] landing", self.drone_id)
        if self._mc:
            self._mc.__exit__(None, None, None)
            self._mc = None
        else:
            self._cf.commander.send_hover_setpoint(0, 0, 0, 0.1)
            time.sleep(1.5)
            self._cf.commander.send_stop_setpoint()

    def set_velocity(self, vx: float, vy: float, vz: float, yaw: float = 0.0) -> None:
        if self._mc:
            self._mc.start_linear_motion(vx, vy, vz)
        else:
            self._cf.commander.send_hover_setpoint(vx, vy, yaw, self._pos[2] + vz * 0.1)

    def get_position(self) -> tuple[float, float, float]:
        return tuple(self._pos)

    def emergency_stop(self) -> None:
        log.warning("[%s] EMERGENCY STOP", self.drone_id)
        try:
            self._cf.commander.send_stop_setpoint()
        finally:
            self._connected = False
            self._scf.close_link()

    def is_connected(self) -> bool:
        return self._connected

    def close(self) -> None:
        if self._connected:
            self._scf.close_link()
            self._connected = False
