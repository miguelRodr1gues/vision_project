"""Differential-drive odometry estimator for the Thymio II robot (ROS-free).

Preserves the exact midpoint integration kinematics, 16-bit signed speed conversion,
deadband filtering, and optional ArUco vision pose fusion from the original
ROS 2 odometry node.
"""

from __future__ import annotations

import math
import threading
import time


def normalize_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def to_signed_motor_speed(value: float) -> float:
    """Convert unsigned 16-bit Aseba speed (0..65535) to signed and clamp to physical range."""
    if value > 32767.0:
        value -= 65536.0
    return max(-600.0, min(600.0, value))


def integrate_differential_step(
    x: float,
    y: float,
    theta: float,
    left_speed_raw: float,
    right_speed_raw: float,
    dt: float,
    wheel_base: float,
    motor_speed_scale: float,
    speed_deadband: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Advance differential-drive pose by dt seconds using midpoint integration.

    Returns (new_x, new_y, new_theta, linear_vel_mps, angular_vel_radps).
    """
    if dt <= 0.0:
        return x, y, theta, 0.0, 0.0

    left_signed = to_signed_motor_speed(left_speed_raw)
    right_signed = to_signed_motor_speed(right_speed_raw)

    left = 0.0 if abs(left_signed) < speed_deadband else left_signed
    right = 0.0 if abs(right_signed) < speed_deadband else right_signed

    v_left = left * motor_speed_scale
    v_right = right * motor_speed_scale

    linear_vel = 0.5 * (v_right + v_left)
    angular_vel = (v_right - v_left) / wheel_base

    theta_mid = theta + 0.5 * angular_vel * dt
    new_x = x + linear_vel * math.cos(theta_mid) * dt
    new_y = y + linear_vel * math.sin(theta_mid) * dt
    new_theta = normalize_angle(theta + angular_vel * dt)

    return new_x, new_y, new_theta, linear_vel, angular_vel


class ThymioOdometry:
    """Thread-safe differential-drive odometry estimator for Thymio II."""

    def __init__(
        self,
        wheel_base: float = 0.095,
        motor_speed_scale: float = 0.0004,
        speed_deadband: float = 8.0,
        integrate_only_when_commanded: bool = True,
        cmd_active_timeout: float = 0.6,
        vision_alpha: float = 0.90,
    ) -> None:
        if wheel_base <= 0.0:
            raise ValueError('wheel_base must be > 0.0')

        self.wheel_base = float(wheel_base)
        self.motor_speed_scale = float(motor_speed_scale)
        self.speed_deadband = float(speed_deadband)
        self.integrate_only_when_commanded = bool(integrate_only_when_commanded)
        self.cmd_active_timeout = float(cmd_active_timeout)
        self.vision_alpha = max(0.0, min(1.0, float(vision_alpha)))

        self._lock = threading.Lock()
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.linear_vel = 0.0
        self.angular_vel = 0.0

        self.last_left_raw = 0.0
        self.last_right_raw = 0.0
        self._last_update_time: float = time.monotonic()
        self._last_nonzero_cmd_time: float | None = None

    def notify_velocity_command(
        self, linear_x: float, angular_z: float, now_sec: float | None = None
    ) -> None:
        """Record that a non-zero velocity command was sent to the motors."""
        if abs(linear_x) > 1e-4 or abs(angular_z) > 1e-4:
            ts = time.monotonic() if now_sec is None else now_sec
            with self._lock:
                self._last_nonzero_cmd_time = ts

    def _is_motion_commanded_unlocked(self, now_sec: float) -> bool:
        if not self.integrate_only_when_commanded:
            return True
        if self._last_nonzero_cmd_time is None:
            return False
        return (now_sec - self._last_nonzero_cmd_time) <= self.cmd_active_timeout

    def update(
        self,
        left_speed_raw: float,
        right_speed_raw: float,
        now_sec: float | None = None,
    ) -> tuple[float, float, float]:
        """Integrate one odometry step from raw Thymio motor speeds."""
        now = time.monotonic() if now_sec is None else now_sec
        with self._lock:
            dt = now - self._last_update_time
            self._last_update_time = now

            if dt <= 0.0 or dt > 0.5:
                self.last_left_raw = float(left_speed_raw)
                self.last_right_raw = float(right_speed_raw)
                return self.x, self.y, self.theta

            if not self._is_motion_commanded_unlocked(now):
                self.linear_vel = 0.0
                self.angular_vel = 0.0
                return self.x, self.y, self.theta

            self.last_left_raw = float(left_speed_raw)
            self.last_right_raw = float(right_speed_raw)

            self.x, self.y, self.theta, self.linear_vel, self.angular_vel = (
                integrate_differential_step(
                    x=self.x,
                    y=self.y,
                    theta=self.theta,
                    left_speed_raw=self.last_left_raw,
                    right_speed_raw=self.last_right_raw,
                    dt=dt,
                    wheel_base=self.wheel_base,
                    motor_speed_scale=self.motor_speed_scale,
                    speed_deadband=self.speed_deadband,
                )
            )
            return self.x, self.y, self.theta

    def fuse_vision_pose(self, vx: float, vy: float, vtheta: float) -> tuple[float, float, float]:
        """Fuse absolute pose from ArUco overhead camera into odometry."""
        with self._lock:
            alpha = self.vision_alpha
            self.x = (1.0 - alpha) * self.x + alpha * float(vx)
            self.y = (1.0 - alpha) * self.y + alpha * float(vy)
            angle_diff = normalize_angle(float(vtheta) - self.theta)
            self.theta = normalize_angle(self.theta + alpha * angle_diff)
            return self.x, self.y, self.theta

    def reset(self, x: float = 0.0, y: float = 0.0, theta: float = 0.0) -> None:
        """Reset odometry pose to origin (or specified coordinates)."""
        with self._lock:
            self.x = float(x)
            self.y = float(y)
            self.theta = normalize_angle(float(theta))
            self.linear_vel = 0.0
            self.angular_vel = 0.0
            self._last_update_time = time.monotonic()

    def get_pose(self) -> tuple[float, float, float]:
        with self._lock:
            return self.x, self.y, self.theta

    def get_twist(self) -> tuple[float, float]:
        with self._lock:
            return self.linear_vel, self.angular_vel
