"""Direct Python hardware driver for the physical Thymio II via thymiodirect.

Replaces the ROS 2 thymio_driver node while preserving all motor mapping gains,
clamping, sensor reading layouts, LED control, and command watchdog behavior.
Compatible with native Windows 11 (COM ports) and Linux/macOS serial ports.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable

try:
    from thymiodirect import Connection, Thymio
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Missing Python dependency 'thymiodirect'. "
        "Install project dependencies with: pip install -r requirements.txt"
    ) from exc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SensorSnapshot:
    """Thread-safe snapshot of the latest Thymio II sensor readings."""

    proximity: list[int]
    ground: list[int]
    buttons: list[int]
    motor_speed: list[float]
    timestamp: float
    have_data: bool


def list_serial_ports() -> list[str]:
    """Return available serial port device names (e.g. ['COM3', 'COM4'] on Windows)."""
    try:
        from serial.tools import list_ports

        return [port.device for port in list_ports.comports()]
    except Exception:
        return []


class ThymioDriver:
    """Direct hardware-access driver for the physical Thymio II robot."""

    def __init__(
        self,
        serial_port: str | None = None,
        linear_gain: float = 500.0,
        angular_gain: float = 250.0,
        max_motor_target: int = 500,
        cmd_vel_timeout: float = 0.5,
        auto_connect: bool = True,
    ) -> None:
        self.serial_port = serial_port
        self.linear_gain = float(linear_gain)
        self.angular_gain = float(angular_gain)
        self.max_motor_target = int(max_motor_target)
        self.cmd_vel_timeout = float(cmd_vel_timeout)

        # Shared sensor state updated by thymiodirect observer callback.
        self._data_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._proximity: list[int] = [0] * 7
        self._ground: list[int] = [0] * 2
        self._buttons: list[int] = [0] * 5
        self._motor_speed: list[float] = [0.0, 0.0]
        self._last_sensor_time: float = 0.0
        self._have_data: bool = False

        # Watchdog state: stop motors if velocity commands stop arriving.
        self._last_cmd_time: float = time.monotonic()
        self._motors_active: bool = False
        self._last_cmd_vel: tuple[float, float] = (0.0, 0.0)
        self._connected: bool = False

        # Serial/wireless write deduplication & throttling (prevents RF queue saturation).
        self._last_sent_motor_targets: tuple[int, int] | None = None
        self._last_motor_write_time: float = 0.0
        self._min_motor_write_interval: float = 0.04  # max ~25 Hz for non-stop updates
        self._last_sent_led: tuple[int, int, int] | None = None

        self.th: Thymio | None = None
        self.thymio_id: int | None = None
        self.resolved_port: str | None = None

        self._stop_watchdog = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._sensor_listeners: list[Callable[[SensorSnapshot], None]] = []

        if auto_connect:
            self.connect()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> None:
        """Connect to the Thymio II over USB serial and start the safety watchdog."""
        if self._connected:
            return

        port = self.serial_port or Connection.serial_default_port()
        if not port:
            available = list_serial_ports()
            ports_hint = ', '.join(available) if available else 'none detected'
            raise RuntimeError(
                'Could not auto-detect a Thymio II serial port. '
                f'Available ports: {ports_hint}. '
                'Connect the Thymio via USB, turn it on, or pass --port COMx explicitly.'
            )

        self.resolved_port = str(port)
        logger.info('Connecting to Thymio II on %s...', self.resolved_port)

        self.th = Thymio(
            serial_port=self.resolved_port,
            on_connect=lambda node_id: logger.info('Thymio node %s connected.', node_id),
        )
        self.th.connect()
        self.thymio_id = self.th.first_node()
        self.th.set_variable_observer(self.thymio_id, self._thymio_callback)

        self._connected = True
        self._last_cmd_time = time.monotonic()
        self._last_sent_motor_targets = None
        self._last_motor_write_time = 0.0
        self._last_sent_led = None
        self._stop_watchdog.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name='thymio-watchdog',
            daemon=True,
        )
        self._watchdog_thread.start()
        logger.info('Thymio direct driver ready on %s.', self.resolved_port)

    def disconnect(self) -> None:
        """Stop the robot safely, stop the watchdog, and close the serial connection."""
        self._stop_watchdog.set()
        if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=1.0)
        self._watchdog_thread = None

        try:
            self.stop_robot(force=True)
        except Exception:
            pass

        if self.th is not None:
            try:
                if hasattr(self.th, 'disconnect'):
                    self.th.disconnect()
            except Exception:
                pass
        self.th = None
        self.thymio_id = None
        self._connected = False
        logger.info('Thymio direct driver disconnected.')

    @property
    def is_connected(self) -> bool:
        return self._connected and self.th is not None and self.thymio_id is not None

    def __enter__(self) -> 'ThymioDriver':
        if not self._connected:
            self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.disconnect()

    # ------------------------------------------------------------------
    # Thymio -> Python (Sensors)
    # ------------------------------------------------------------------
    def _thymio_callback(self, node_id: int) -> None:
        """Copy the latest Thymio variables into thread-safe local storage."""
        if self.th is None:
            return
        now = time.monotonic()
        proximity = [int(v) for v in self.th[node_id]['prox.horizontal']]
        ground = [int(v) for v in self.th[node_id]['prox.ground.reflected']]
        buttons = [
            int(self.th[node_id]['button.forward']),
            int(self.th[node_id]['button.backward']),
            int(self.th[node_id]['button.left']),
            int(self.th[node_id]['button.right']),
            int(self.th[node_id]['button.center']),
        ]
        motor_speed = [
            float(self.th[node_id]['motor.left.speed']),
            float(self.th[node_id]['motor.right.speed']),
        ]

        with self._data_lock:
            self._proximity = proximity
            self._ground = ground
            self._buttons = buttons
            self._motor_speed = motor_speed
            self._last_sensor_time = now
            self._have_data = True
            listeners = list(self._sensor_listeners)

        if listeners:
            snapshot = SensorSnapshot(
                proximity=proximity.copy(),
                ground=ground.copy(),
                buttons=buttons.copy(),
                motor_speed=motor_speed.copy(),
                timestamp=now,
                have_data=True,
            )
            for listener in listeners:
                try:
                    listener(snapshot)
                except Exception:
                    logger.exception('Error in Thymio sensor listener')

    def add_sensor_listener(self, callback: Callable[[SensorSnapshot], None]) -> None:
        with self._data_lock:
            self._sensor_listeners.append(callback)

    def get_sensor_snapshot(self) -> SensorSnapshot:
        with self._data_lock:
            return SensorSnapshot(
                proximity=self._proximity.copy(),
                ground=self._ground.copy(),
                buttons=self._buttons.copy(),
                motor_speed=self._motor_speed.copy(),
                timestamp=self._last_sensor_time,
                have_data=self._have_data,
            )

    def get_proximity(self) -> list[int]:
        with self._data_lock:
            return self._proximity.copy()

    def get_ground(self) -> list[int]:
        with self._data_lock:
            return self._ground.copy()

    def get_buttons(self) -> list[int]:
        with self._data_lock:
            return self._buttons.copy()

    def get_motor_speed(self) -> list[float]:
        with self._data_lock:
            return self._motor_speed.copy()

    def have_sensor_data(self) -> bool:
        with self._data_lock:
            return self._have_data

    # ------------------------------------------------------------------
    # Python -> Thymio (Motors & LEDs)
    # ------------------------------------------------------------------
    def set_velocity(self, linear_x: float, angular_z: float) -> tuple[int, int]:
        """Map (linear_x, angular_z) commands to clamped left/right motor targets."""
        linear_command = float(linear_x) * self.linear_gain
        angular_command = float(angular_z) * self.angular_gain

        left_target = self.clamp_motor_target(linear_command - angular_command)
        right_target = self.clamp_motor_target(linear_command + angular_command)

        self.set_motor_targets(left_target, right_target)
        with self._data_lock:
            self._last_cmd_vel = (float(linear_x), float(angular_z))
            self._last_cmd_time = time.monotonic()
            self._motors_active = left_target != 0 or right_target != 0
        return left_target, right_target

    def set_motor_targets(self, left: int, right: int) -> None:
        """Write raw clamped motor targets to the Thymio II (deduplicated & rate-limited)."""
        left_clamped = self.clamp_motor_target(left)
        right_clamped = self.clamp_motor_target(right)
        targets = (left_clamped, right_clamped)
        now = time.monotonic()

        with self._data_lock:
            self._last_cmd_time = now
            self._motors_active = left_clamped != 0 or right_clamped != 0

        with self._io_lock:
            if not self.is_connected:
                return
            is_stop = left_clamped == 0 and right_clamped == 0
            if targets == self._last_sent_motor_targets:
                return
            if (
                not is_stop
                and (now - self._last_motor_write_time) < self._min_motor_write_interval
            ):
                return
            assert self.th is not None and self.thymio_id is not None
            self.th[self.thymio_id]['motor.left.target'] = left_clamped
            self.th[self.thymio_id]['motor.right.target'] = right_clamped
            self._last_sent_motor_targets = targets
            self._last_motor_write_time = now

    def set_led(self, r: int, g: int, b: int) -> None:
        """Set the top RGB LED (each channel clamped to 0..32)."""
        rgb = [max(0, min(32, int(value))) for value in (r, g, b)]
        rgb_key = (rgb[0], rgb[1], rgb[2])
        with self._io_lock:
            if not self.is_connected:
                return
            if rgb_key == self._last_sent_led:
                return
            assert self.th is not None and self.thymio_id is not None
            self.th[self.thymio_id]['leds.top'] = rgb
            self._last_sent_led = rgb_key

    def stop_robot(self, force: bool = False) -> None:
        """Immediately command both motors to zero."""
        now = time.monotonic()
        with self._data_lock:
            self._motors_active = False
            self._last_cmd_vel = (0.0, 0.0)
        with self._io_lock:
            if self.is_connected and (
                force or self._last_sent_motor_targets != (0, 0)
            ):
                assert self.th is not None and self.thymio_id is not None
                self.th[self.thymio_id]['motor.left.target'] = 0
                self.th[self.thymio_id]['motor.right.target'] = 0
                self._last_sent_motor_targets = (0, 0)
                self._last_motor_write_time = now

    def clamp_motor_target(self, value: float | int) -> int:
        return max(-self.max_motor_target, min(self.max_motor_target, int(value)))

    def get_last_commanded_velocity(self) -> tuple[float, float]:
        with self._data_lock:
            return self._last_cmd_vel

    # ------------------------------------------------------------------
    # Safety watchdog
    # ------------------------------------------------------------------
    def _watchdog_loop(self) -> None:
        """Stop the robot if no velocity command arrives within cmd_vel_timeout."""
        while not self._stop_watchdog.wait(0.10):
            with self._data_lock:
                should_stop = (
                    self._motors_active
                    and (time.monotonic() - self._last_cmd_time) > self.cmd_vel_timeout
                )
            if should_stop:
                logger.debug('Command watchdog triggered; stopping robot.')
                self.stop_robot()
