"""
esp_drone_backend.py — hardware backend for ESP32-S2-Drone V1.2 (ESP-Drone).

The ESP-Drone firmware is a Crazyflie port, so cflib drives it over UDP/WiFi.

=== Station-Mode Checklist (do this BEFORE the bootcamp) ===
1. Download ESP-Drone firmware and flash via USB:
       esptool.py --port /dev/ttyUSB0 write_flash 0x0 esp_drone.bin
2. Connect laptop to the drone's default AP (SSID: ESP-Drone_XXXX).
3. Open the Crazyflie client and push the station-mode config:
       SSID:     <your-router-SSID>
       Password: <router-password>
       Static IP: 192.168.1.10X  (101 / 102 / 103 per drone)
       Gateway:  192.168.1.1
4. Reboot the drone — it should join your router.  Verify: ping 192.168.1.10X
5. Repeat for every unit.  Label each drone A/B/C with its IP.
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

DRONE_IPS: dict[str, str] = {
    "A": "192.168.1.101",
    "B": "192.168.1.102",
    "C": "192.168.1.103",
}
UDP_PORT = 2390


def _uri(ip: str) -> str:
    return f"udp://{ip}:{UDP_PORT}"


class EspDroneBackend(DroneBackend):
    """
    Real-hardware backend.  Each instance owns one ESP-Drone connection.

    With positioning=True the drone must have an optical-flow / ToF deck
    fitted; cflib uses onboard position estimates for MotionCommander.
    Without it we rely on timed hops (less accurate but functional).
    """

    def __init__(self, drone_id: str, ip: Optional[str] = None, positioning: bool = False):
        if not HAS_CFLIB:
            raise RuntimeError("cflib not installed — run: pip install cflib")

        self.drone_id = drone_id
        self._ip = ip or DRONE_IPS[drone_id]
        self._uri = _uri(self._ip)
        self._positioning = positioning

        self._cf: Optional[Crazyflie] = None
        self._scf: Optional[SyncCrazyflie] = None
        self._mc: Optional["MotionCommander"] = None

        self._pos = [0.0, 0.0, 0.0]
        self._connected = False

        crtp.init_drivers(enable_debug_driver=False)
        self._connect()

    # --- connection ---

    def _connect(self) -> None:
        log.info("[%s] connecting to %s", self.drone_id, self._uri)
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

    # --- DroneBackend interface ---

    def takeoff(self, height: float = 0.5) -> None:
        if self._positioning:
            self._mc = MotionCommander(self._scf, default_height=height)
            self._mc.__enter__()
        else:
            # Timed hop: ramp thrust, wait, then hold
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
            # Velocity-mode hover setpoint: vx[m/s], vy[m/s], yaw[deg/s], z[m]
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


def preflight_check(drone_ids: list[str] | None = None) -> bool:
    """Ping each drone IP; return True only if all respond."""
    import subprocess
    ids = drone_ids or list(DRONE_IPS.keys())
    all_ok = True
    for did in ids:
        ip = DRONE_IPS[did]
        result = subprocess.run(
            ["ping", "-c", "1", "-W", "1", ip],
            capture_output=True,
        )
        ok = result.returncode == 0
        status = "OK" if ok else "FAIL"
        log.info("  drone %s  (%s)  %s", did, ip, status)
        all_ok = all_ok and ok
    return all_ok
