"""Autonomous maze navigation controller with A* planning and dynamic replanning (ROS-free).

Communicates directly with thymio_driver.py (or SimulatedThymioDriver) for motor
commands, LED control, and proximity sensor readings, while preserving all
existing navigation logic, state machine, PD visual rotation controller,
corridor speed logic, and dynamic obstacle replanning.
"""

from __future__ import annotations

import logging
import math
import threading
import time

from thymio_maze.navigation.mapping import (
    FREE,
    MazeMap,
    Position,
    grid_to_world,
    world_to_grid,
)
from thymio_maze.navigation.obstacle_manager import ObstacleManager
from thymio_maze.navigation.path_planning import PathfindingResult, astar
from thymio_maze.robot.odometry import ThymioOdometry

logger = logging.getLogger(__name__)

STATE_WAITING_FOR_MAP = 'WAITING_FOR_MAP'
STATE_IDLE = 'IDLE'
STATE_WAITING_FOR_START = 'WAITING_FOR_START'
STATE_NAVIGATING = 'NAVIGATING'
STATE_OBSTACLE_DETECTED = 'OBSTACLE_DETECTED'
STATE_REPLANNING = 'REPLANNING'
STATE_GOAL_REACHED = 'GOAL_REACHED'
STATE_BLOCKED = 'BLOCKED'

LED_OFF = (0, 0, 0)
LED_BLUE = (0, 0, 32)
LED_RED = (32, 0, 0)
LED_YELLOW = (32, 28, 0)
LED_GREEN = (0, 32, 0)

LED_COLORS: dict[str, tuple[int, int, int]] = {
    STATE_WAITING_FOR_MAP: LED_OFF,
    STATE_IDLE: LED_OFF,
    STATE_WAITING_FOR_START: LED_OFF,
    STATE_NAVIGATING: LED_BLUE,
    STATE_OBSTACLE_DETECTED: LED_RED,
    STATE_REPLANNING: LED_YELLOW,
    STATE_GOAL_REACHED: LED_GREEN,
    STATE_BLOCKED: LED_RED,
}

OBSTACLE_LED_HOLD_SEC = 0.45
REPLAN_LED_HOLD_SEC = 0.80
REPLAN_BLINK_PERIOD_SEC = 0.15
GOAL_BLINK_DURATION_SEC = 3.0
GOAL_BLINK_PERIOD_SEC = 0.25


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class MazeNavigationController:
    """Plans A* trajectories, follows waypoints, and replans on physical obstacles."""

    def __init__(
        self,
        driver,
        maze_map: MazeMap,
        obstacle_manager: ObstacleManager,
        odometry: ThymioOdometry | None = None,
        use_vision: bool = False,
        linear_speed: float = 0.22,
        fast_linear_speed: float = 0.34,
        angular_speed: float = 0.22,
        min_angular_speed: float = 0.09,
        angular_kp: float = 0.75,
        angular_ki: float = 0.05,
        angular_kd: float = 0.20,
        angular_integral_limit: float = 0.35,
        position_tolerance_m: float = 0.12,
        heading_tolerance_rad: float = 0.12,
        rotate_enter_rad: float = 0.30,
        align_confirm_cycles: int = 1,
        start_tolerance_m: float = 0.35,
        pose_timeout_sec: float = 1.5,
        emergency_stop_threshold: int = 1800,
        center_kp: float = 2.2,
        center_margin_m: float = 0.04,
        control_rate_hz: float = 40.0,
        auto_start: bool = False,
    ) -> None:
        self.driver = driver
        self.maze_map = maze_map
        self.obstacle_manager = obstacle_manager
        self.odometry = odometry
        self.use_vision = bool(use_vision)

        self.linear_speed = float(linear_speed)
        self.fast_linear_speed = float(fast_linear_speed)
        self.angular_speed = float(angular_speed)
        self.min_angular_speed = float(min_angular_speed)
        self.angular_kp = float(angular_kp)
        self.angular_ki = float(angular_ki)
        self.angular_kd = float(angular_kd)
        self.angular_integral_limit = max(0.0, float(angular_integral_limit))
        self.position_tolerance_m = float(position_tolerance_m)
        self.heading_tolerance_rad = float(heading_tolerance_rad)
        self.rotate_enter_rad = float(rotate_enter_rad)
        self.align_confirm_cycles = max(1, int(align_confirm_cycles))
        self.start_tolerance_m = float(start_tolerance_m)
        self.pose_timeout_sec = float(pose_timeout_sec)
        self.emergency_stop_threshold = int(emergency_stop_threshold)
        self.center_kp = float(center_kp)
        self.center_margin_m = float(center_margin_m)
        self.control_rate_hz = max(1.0, float(control_rate_hz))
        self.auto_start = bool(auto_start)

        self._lock = threading.RLock()

        # Robot pose and sensors
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        self.have_odom = not self.use_vision
        self.vision_markers_visible = not self.use_vision
        self.last_odom_time_sec: float | None = (
            None if self.use_vision else time.monotonic()
        )
        self.front_proximity_max = 0
        self.front_center_proximity_max = 0

        # Current plan and state machine
        self.state = STATE_IDLE
        self.last_result: PathfindingResult | None = None
        self.current_path: list[Position] = []
        self.visited_path_cells: set[Position] = set()
        self.trajectory: list[tuple[float, float]] = []
        self.waypoint_index = 0
        self.replan_count = 0
        self._has_started_run = False

        # LED & visual phase timing state
        self._pending_resume_nav = False
        self._phase_until_sec: float | None = None
        self._goal_blink_end_sec: float | None = None
        self._goal_blink_on = False
        self._goal_blink_last_toggle_sec = 0.0
        self._replan_blink_on = False
        self._replan_blink_last_toggle_sec = 0.0
        self._is_rotating = False
        self._prev_heading_error: float | None = None
        self._prev_heading_time_sec: float | None = None
        self._heading_integral = 0.0
        self._aligned_count = 0

        self._stop_event = threading.Event()
        self._control_thread: threading.Thread | None = None

        # Deferred hardware I/O commands (flushed outside self._lock to avoid GUI/vision stalls).
        self._pending_velocity: tuple[float, float] | None = None
        self._pending_stop: bool = False
        self._pending_led: tuple[int, int, int] | None = None

        # Plan initial path from start cell
        self._plan_from_cell(self.maze_map.start)
        if self.auto_start and self.current_path:
            self._set_state(STATE_NAVIGATING)
        self._flush_driver_commands(*self._pop_pending_driver_commands())
        logger.info('Maze navigation controller initialized (use_vision=%s).', self.use_vision)

    # ------------------------------------------------------------------
    # Background execution
    # ------------------------------------------------------------------
    def start_background(self) -> None:
        if self._control_thread is not None and self._control_thread.is_alive():
            return
        self._stop_event.clear()
        self._control_thread = threading.Thread(
            target=self._run_loop, name='maze-navigation', daemon=True
        )
        self._control_thread.start()

    def stop_background(self) -> None:
        self._stop_event.set()
        if self._control_thread is not None and self._control_thread.is_alive():
            self._control_thread.join(timeout=1.5)
        self.stop_robot()

    def _run_loop(self) -> None:
        period = 1.0 / self.control_rate_hz
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            self.step()
            remaining = period - (time.monotonic() - t0)
            if remaining > 0.0:
                self._stop_event.wait(remaining)

    def step(self) -> None:
        """Execute one complete sensor/odometry/obstacle/control/LED update cycle."""
        with self._lock:
            self._update_sensors_and_pose()
            self._led_and_phase_loop()
            self.control_loop()
            pending = self._pop_pending_driver_commands()
        self._flush_driver_commands(*pending)

    # ------------------------------------------------------------------
    # Direct sensor & pose updates
    # ------------------------------------------------------------------
    def on_vision_pose(
        self, x: float, y: float, theta: float, timestamp: float | None = None
    ) -> None:
        """Receive absolute robot pose (x, y, theta) directly from VisionLocalizer.

        Only updates pose state; motor commands are issued exclusively by the
        navigation thread so the camera thread never blocks on serial/RF I/O.
        """
        now = time.monotonic() if timestamp is None else timestamp
        vx = float(x)
        vy = float(y)
        vtheta = normalize_angle(float(theta))
        with self._lock:
            if self.odometry is not None:
                if not self.have_odom:
                    self.odometry.reset(vx, vy, vtheta)
                    self.robot_x, self.robot_y, self.robot_theta = vx, vy, vtheta
                else:
                    self.robot_x, self.robot_y, self.robot_theta = (
                        self.odometry.fuse_vision_pose(vx, vy, vtheta)
                    )
            else:
                self.robot_x = vx
                self.robot_y = vy
                self.robot_theta = vtheta
            self.have_odom = True
            self.vision_markers_visible = True
            self.last_odom_time_sec = now

    def on_vision_lost(self) -> None:
        """Stop the robot when any of the 4 corner IDs or robot ID is not visible."""
        with self._lock:
            was_visible = self.vision_markers_visible
            self.vision_markers_visible = False
            if was_visible:
                self._queue_stop_robot()

    def _update_sensors_and_pose(self) -> None:
        snapshot = self.driver.get_sensor_snapshot()
        if len(snapshot.proximity) >= 5:
            self.front_proximity_max = max(int(v) for v in snapshot.proximity[0:5])
            self.front_center_proximity_max = max(int(v) for v in snapshot.proximity[1:4])

        # Continuously integrate wheel odometry when tracking is active.
        if self.odometry is not None and (
            not self.use_vision or (self.have_odom and self.vision_markers_visible)
        ):
            left_raw, right_raw = snapshot.motor_speed
            now = time.monotonic()
            x, y, theta = self.odometry.update(left_raw, right_raw, now)
            self.robot_x = x
            self.robot_y = y
            self.robot_theta = theta
            if not self.use_vision:
                self.have_odom = True
                self.last_odom_time_sec = now

        if self.have_odom and self.state == STATE_NAVIGATING:
            if not self.trajectory or math.hypot(
                self.robot_x - self.trajectory[-1][0],
                self.robot_y - self.trajectory[-1][1],
            ) >= 0.015:
                self.trajectory.append((self.robot_x, self.robot_y))
                if len(self.trajectory) > 2000:
                    self.trajectory = self.trajectory[-2000:]

        if self.have_odom and self.current_path and self.state == STATE_NAVIGATING:
            robot_cell = self.get_robot_cell()
            if (
                robot_cell in self.current_path
                and robot_cell != self.maze_map.start
                and robot_cell != self.maze_map.goal
            ):
                self.visited_path_cells.add(robot_cell)

        # Project front IR detections into dynamic maze obstacles while moving forward.
        if (
            self.have_odom
            and self.state == STATE_NAVIGATING
            and not self._is_rotating
            and len(snapshot.proximity) >= 5
        ):
            newly_confirmed = self.obstacle_manager.update_from_proximity(
                snapshot.proximity, self.robot_x, self.robot_y, self.robot_theta
            )
            if newly_confirmed:
                self._check_path_for_obstacles()

    # ------------------------------------------------------------------
    # Direct control API (replaces ROS 2 Trigger services)
    # ------------------------------------------------------------------
    def start_navigation(self) -> tuple[bool, str]:
        with self._lock:
            if self.state == STATE_BLOCKED:
                self._queue_stop_robot()
                msg = 'Robot is BLOCKED (no free cells to goal). Generate a new maze to restart.'
                logger.warning(msg)
                result = (False, msg)
            elif self.use_vision and (
                not self._has_started_run or self.state == STATE_GOAL_REACHED
            ) and not (self._has_fresh_pose() and self._is_near_start_point()):
                self._queue_stop_robot()
                self._set_state(STATE_WAITING_FOR_START)
                msg = 'Armed: waiting for camera (4 corners + ID 10) near START (0,0).'
                logger.info(msg)
                result = (True, msg)
            else:
                if self.state == STATE_GOAL_REACHED:
                    self.visited_path_cells.clear()
                    self.trajectory.clear()
                if self.use_vision and (
                    not self._has_started_run or self.state == STATE_GOAL_REACHED
                ):
                    self._plan_from_current_position()

                if not self.current_path or self.state == STATE_GOAL_REACHED:
                    ok = self._plan_from_current_position()
                    if not ok:
                        self._set_state(STATE_BLOCKED)
                        result = (False, 'No valid A* path available.')
                    else:
                        self._has_started_run = True
                        self._set_state(STATE_NAVIGATING)
                        msg = f'Navigation started ({len(self.current_path) - 1} steps).'
                        logger.info(msg)
                        result = (True, msg)
                else:
                    self._has_started_run = True
                    self._set_state(STATE_NAVIGATING)
                    msg = f'Navigation started ({len(self.current_path) - 1} steps).'
                    logger.info(msg)
                    result = (True, msg)
            pending = self._pop_pending_driver_commands()
        self._flush_driver_commands(*pending)
        return result

    def stop_navigation(self) -> tuple[bool, str]:
        with self._lock:
            self._queue_stop_robot()
            self._set_state(STATE_IDLE)
            msg = 'Navigation stopped.'
            logger.info(msg)
            pending = self._pop_pending_driver_commands()
        self._flush_driver_commands(*pending)
        return True, msg

    def replan(self) -> tuple[bool, str]:
        with self._lock:
            self._pending_resume_nav = self.state == STATE_NAVIGATING
            self._queue_stop_robot()
            self._set_state(STATE_REPLANNING)
            ok = self._plan_from_current_position()
            if ok and self.last_result is not None:
                self._phase_until_sec = time.monotonic() + REPLAN_LED_HOLD_SEC
                result = (
                    True,
                    f'Path planned: {len(self.current_path) - 1} steps '
                    f'({self.last_result.execution_time_ms:.2f} ms).',
                )
            else:
                self._phase_until_sec = None
                self._set_state(STATE_BLOCKED)
                result = (False, 'No path found to goal.')
            pending = self._pop_pending_driver_commands()
        self._flush_driver_commands(*pending)
        return result

    def regenerate_map(self) -> tuple[bool, str]:
        with self._lock:
            self._queue_stop_robot()
            if self.odometry is not None:
                self.odometry.reset()
            if not self.use_vision:
                self.robot_x = 0.0
                self.robot_y = 0.0
                self.robot_theta = 0.0
                self.have_odom = True
                self.last_odom_time_sec = time.monotonic()

            self.obstacle_manager.clear()
            self.maze_map.regenerate()
            self.visited_path_cells.clear()
            self.trajectory.clear()

            self.replan_count = 0
            self._has_started_run = False
            self._phase_until_sec = None
            self._is_rotating = False
            self._aligned_count = 0
            self._prev_heading_error = None
            self._prev_heading_time_sec = None
            self._heading_integral = 0.0
            self._set_state(STATE_IDLE)
            self._plan_from_cell(self.maze_map.start)
            if self.auto_start and self.current_path:
                self._set_state(STATE_NAVIGATING)
            msg = f'Map regenerated ({self.maze_map.rows}x{self.maze_map.cols}).'
            logger.info(msg)
            pending = self._pop_pending_driver_commands()
        self._flush_driver_commands(*pending)
        return True, msg

    # ------------------------------------------------------------------
    # Planning & Replanning
    # ------------------------------------------------------------------
    def _has_fresh_pose(self) -> bool:
        if not self.have_odom or self.last_odom_time_sec is None:
            return False
        if not self.use_vision:
            return True
        if not self.vision_markers_visible:
            return False
        return (time.monotonic() - self.last_odom_time_sec) <= self.pose_timeout_sec

    def _is_near_start_point(self) -> bool:
        sx, sy = grid_to_world(
            self.maze_map.start[0],
            self.maze_map.start[1],
            self.maze_map.cell_size_m,
            self.maze_map.start,
        )
        return math.hypot(self.robot_x - sx, self.robot_y - sy) <= self.start_tolerance_m

    def get_robot_cell(self) -> Position:
        if not self.have_odom:
            return self.maze_map.start
        r, c = world_to_grid(
            self.robot_x, self.robot_y, self.maze_map.cell_size_m, self.maze_map.start
        )
        r = max(0, min(self.maze_map.rows - 1, r))
        c = max(0, min(self.maze_map.cols - 1, c))
        return (r, c)

    def _nearest_free_cell(self, cell: Position, blocked: set[Position]) -> Position:
        base_grid = self.maze_map.get_grid_copy()
        rows, cols = self.maze_map.rows, self.maze_map.cols
        r0, c0 = cell
        if (
            0 <= r0 < rows
            and 0 <= c0 < cols
            and base_grid[r0][c0] == FREE
            and (r0, c0) not in blocked
        ):
            return (r0, c0)

        best_cell = cell
        best_dist = float('inf')
        for r in range(rows):
            for c in range(cols):
                if base_grid[r][c] == FREE and (r, c) not in blocked:
                    d = abs(r - r0) + abs(c - c0)
                    if d < best_dist:
                        best_dist = d
                        best_cell = (r, c)
        return best_cell

    def _plan_from_cell(self, origin_cell: Position) -> bool:
        base_grid = self.maze_map.get_grid_copy()
        dynamic_obstacles = self.maze_map.get_dynamic_obstacles()

        blocked = dynamic_obstacles - {origin_cell}
        origin_cell = self._nearest_free_cell(origin_cell, blocked)
        blocked = dynamic_obstacles - {origin_cell}

        result = astar(base_grid, origin_cell, self.maze_map.goal, blocked_cells=blocked)
        self.last_result = result

        if result.found:
            self.current_path = list(result.path)
            self.waypoint_index = 1 if len(self.current_path) > 1 else 0
            logger.info(
                'A* path found from %s to %s: %d steps, %d expanded (%.2f ms).',
                origin_cell,
                self.maze_map.goal,
                len(self.current_path) - 1,
                result.expanded_nodes,
                result.execution_time_ms,
            )
            return True

        self.current_path = []
        self.waypoint_index = 0
        logger.warning(
            'A* found NO path from %s to %s (dynamic obstacles: %d). Entering BLOCKED state.',
            origin_cell,
            self.maze_map.goal,
            len(dynamic_obstacles),
        )
        return False

    def _plan_from_current_position(self) -> bool:
        return self._plan_from_cell(self.get_robot_cell())

    def _check_path_for_obstacles(self) -> None:
        if not self.current_path:
            return
        if self.state in (STATE_OBSTACLE_DETECTED, STATE_REPLANNING, STATE_BLOCKED):
            return
        dynamic_obstacles = self.maze_map.get_dynamic_obstacles()
        remaining = self.current_path[self.waypoint_index :]
        if any(cell in dynamic_obstacles for cell in remaining):
            self._pending_resume_nav = self.state == STATE_NAVIGATING
            self._queue_stop_robot()
            self.replan_count += 1
            logger.info(
                'Obstacle intersects remaining path! Showing red LED then replanning (#%d)...',
                self.replan_count,
            )
            self._set_state(STATE_OBSTACLE_DETECTED)
            self._phase_until_sec = time.monotonic() + OBSTACLE_LED_HOLD_SEC

    def _led_and_phase_loop(self) -> None:
        now = time.monotonic()

        if self.state == STATE_OBSTACLE_DETECTED and self._phase_until_sec is not None:
            if now >= self._phase_until_sec:
                self._set_state(STATE_REPLANNING)
                ok = self._plan_from_current_position()
                if ok:
                    self._phase_until_sec = now + REPLAN_LED_HOLD_SEC
                else:
                    self._phase_until_sec = None
                    self._set_state(STATE_BLOCKED)
            return

        if self.state == STATE_REPLANNING and self._phase_until_sec is not None:
            if now >= self._phase_until_sec:
                self._phase_until_sec = None
                self._replan_blink_on = False
                self._is_rotating = True
                self._aligned_count = 0
                self._prev_heading_error = None
                self._prev_heading_time_sec = None
                self._heading_integral = 0.0
                self._set_state(
                    STATE_NAVIGATING if self._pending_resume_nav else STATE_IDLE
                )
            elif (now - self._replan_blink_last_toggle_sec) >= REPLAN_BLINK_PERIOD_SEC:
                self._replan_blink_on = not self._replan_blink_on
                self._replan_blink_last_toggle_sec = now
                self._set_led(LED_YELLOW if self._replan_blink_on else LED_OFF)
            return

        if self._goal_blink_end_sec is not None:
            if now >= self._goal_blink_end_sec:
                self._goal_blink_end_sec = None
                self._goal_blink_on = False
                self._set_led(LED_OFF)
            elif (now - self._goal_blink_last_toggle_sec) >= GOAL_BLINK_PERIOD_SEC:
                self._goal_blink_on = not self._goal_blink_on
                self._goal_blink_last_toggle_sec = now
                self._set_led(LED_GREEN if self._goal_blink_on else LED_OFF)

    # ------------------------------------------------------------------
    # Control loop (differential waypoint follower)
    # ------------------------------------------------------------------
    def _has_straight_corridor_ahead(self) -> bool:
        idx = self.waypoint_index
        if idx <= 0 or (idx + 1) >= len(self.current_path):
            return False
        prev_c = self.current_path[idx - 1]
        curr_c = self.current_path[idx]
        next_c = self.current_path[idx + 1]
        return (curr_c[0] - prev_c[0], curr_c[1] - prev_c[1]) == (
            next_c[0] - curr_c[0],
            next_c[1] - curr_c[1],
        )

    def _register_front_obstacle_and_replan(self, target_cell: Position) -> None:
        robot_cell = self.get_robot_cell()
        obstacle_cell = target_cell
        if obstacle_cell == robot_cell and (self.waypoint_index + 1) < len(self.current_path):
            obstacle_cell = self.current_path[self.waypoint_index + 1]
        if obstacle_cell == robot_cell:
            # Project one cell ahead along current heading if target_cell matches robot_cell.
            step_c = int(round(math.cos(self.robot_theta)))
            step_r = -int(round(math.sin(self.robot_theta)))
            cand = (robot_cell[0] + step_r, robot_cell[1] + step_c)
            if 0 <= cand[0] < self.maze_map.rows and 0 <= cand[1] < self.maze_map.cols:
                obstacle_cell = cand

        if obstacle_cell != robot_cell:
            if self.maze_map.add_dynamic_obstacle(obstacle_cell):
                logger.info(
                    'Front IR obstacle detected (center=%d, max=%d): marked %s as obstacle and rerouting.',
                    self.front_center_proximity_max,
                    self.front_proximity_max,
                    obstacle_cell,
                )

        self._pending_resume_nav = True
        self._queue_stop_robot()
        self.replan_count += 1
        self._set_state(STATE_OBSTACLE_DETECTED)
        self._phase_until_sec = time.monotonic() + OBSTACLE_LED_HOLD_SEC

    def _compute_centered_guidance(
        self,
        target_x: float,
        target_y: float,
        cell_size_m: float,
        start: Position,
    ) -> tuple[float, float]:
        """Return (desired_yaw, cross_track_error_m) keeping the robot centered in cells.

        Uses a Stanley-style centerline controller along the segment from the previous
        cell center to the current target cell center so any lateral drift toward cell
        margins is actively corrected back to the middle of the corridor.
        """
        direct_yaw = math.atan2(target_y - self.robot_y, target_x - self.robot_x)
        if self.waypoint_index <= 0 or self.waypoint_index >= len(self.current_path):
            return direct_yaw, 0.0

        prev_cell = self.current_path[self.waypoint_index - 1]
        prev_x, prev_y = grid_to_world(prev_cell[0], prev_cell[1], cell_size_m, start)
        seg_dx = target_x - prev_x
        seg_dy = target_y - prev_y
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len < 1e-6:
            return direct_yaw, 0.0

        ux = seg_dx / seg_len
        uy = seg_dy / seg_len
        rx = self.robot_x - prev_x
        ry = self.robot_y - prev_y

        # Along-track progress and signed cross-track error (+ left, - right).
        along_track = rx * ux + ry * uy
        cte = rx * (-uy) + ry * ux

        # If robot is near/past the target cell center, far behind prev_cell, or has
        # drifted outside the corridor (> 8 cm), aim directly back to target cell center.
        if (
            along_track > (seg_len - 0.025)
            or along_track < (-0.5 * cell_size_m)
            or abs(cte) > 0.08
        ):
            return direct_yaw, cte

        seg_yaw = math.atan2(uy, ux)
        # Zona morta de 2.5 cm no centro para não oscilar em reta.
        if abs(cte) <= 0.025:
            return seg_yaw, cte

        effective_cte = cte - math.copysign(0.025, cte)
        steer_corr = math.atan2(self.center_kp * effective_cte, max(self.linear_speed, 0.14))
        steer_corr = clamp(steer_corr, -0.25, 0.25)
        return normalize_angle(seg_yaw - steer_corr), cte

    def control_loop(self) -> None:
        if self.state == STATE_WAITING_FOR_START:
            if self._has_fresh_pose() and self._is_near_start_point():
                ok = self._plan_from_current_position()
                if ok:
                    self._has_started_run = True
                    self._set_state(STATE_NAVIGATING)
                    logger.info(
                        'Camera locked on 4 corners + robot at START (0,0)! Starting navigation.'
                    )
                else:
                    self._set_state(STATE_BLOCKED)
            return

        if self.state != STATE_NAVIGATING:
            return

        if not self._has_fresh_pose():
            self._queue_stop_robot()
            return

        if not self.current_path or self.waypoint_index >= len(self.current_path):
            self._queue_stop_robot()
            self._set_state(STATE_GOAL_REACHED)
            return

        cell_size_m = self.maze_map.cell_size_m
        start = self.maze_map.start

        while self.waypoint_index < len(self.current_path):
            target_cell = self.current_path[self.waypoint_index]
            target_x, target_y = grid_to_world(
                target_cell[0], target_cell[1], cell_size_m, start
            )
            dx = target_x - self.robot_x
            dy = target_y - self.robot_y
            distance = math.hypot(dx, dy)

            straight_ahead = self._has_straight_corridor_ahead()
            # Require tighter centering at turns/goal so the robot reaches the cell
            # middle instead of cutting corners along cell margins.
            tol = (
                min(self.position_tolerance_m, 0.34 * cell_size_m)
                if straight_ahead
                else min(self.position_tolerance_m, 0.24 * cell_size_m)
            )
            reached = distance <= tol
            passed = False
            if (
                not reached
                and straight_ahead
                and (self.waypoint_index + 1) < len(self.current_path)
            ):
                next_cell = self.current_path[self.waypoint_index + 1]
                nx, ny = grid_to_world(next_cell[0], next_cell[1], cell_size_m, start)
                if math.hypot(nx - self.robot_x, ny - self.robot_y) < distance:
                    passed = True

            if reached or passed:
                if (
                    target_cell != self.maze_map.start
                    and target_cell != self.maze_map.goal
                ):
                    self.visited_path_cells.add(target_cell)
                self.waypoint_index += 1
                continue
            break

        if self.waypoint_index >= len(self.current_path):
            self._queue_stop_robot()
            self._set_state(STATE_GOAL_REACHED)
            logger.info('Goal reached!')
            return

        target_cell = self.current_path[self.waypoint_index]
        target_x, target_y = grid_to_world(
            target_cell[0], target_cell[1], cell_size_m, start
        )

        desired_yaw, cte = self._compute_centered_guidance(
            target_x, target_y, cell_size_m, start
        )
        heading_error = normalize_angle(desired_yaw - self.robot_theta)

        now_sec = time.monotonic()
        d_error = 0.0
        if (
            self._prev_heading_error is not None
            and self._prev_heading_time_sec is not None
        ):
            dt = now_sec - self._prev_heading_time_sec
            if 0.005 <= dt <= 0.5:
                d_error = normalize_angle(heading_error - self._prev_heading_error) / dt
                d_error = clamp(d_error, -4.0, 4.0)
                self._heading_integral = clamp(
                    self._heading_integral + (heading_error * dt),
                    -self.angular_integral_limit,
                    self.angular_integral_limit,
                )
        self._prev_heading_error = heading_error
        self._prev_heading_time_sec = now_sec

        if self._is_rotating:
            if abs(heading_error) <= self.heading_tolerance_rad:
                self._aligned_count += 1
                self._queue_stop_robot()
                if self._aligned_count >= self.align_confirm_cycles:
                    self._is_rotating = False
                    self._aligned_count = 0
                    self._heading_integral = 0.0
                return
            self._aligned_count = 0
        else:
            if abs(heading_error) > self.rotate_enter_rad:
                self._is_rotating = True
                self._aligned_count = 0
                self._heading_integral = 0.0

        if self._is_rotating:
            pid_out = (
                (self.angular_kp * heading_error)
                + (self.angular_ki * self._heading_integral)
                + (self.angular_kd * d_error)
            )
            if pid_out * heading_error < 0.0:
                pid_out = 0.0
            elif abs(pid_out) < self.min_angular_speed:
                pid_out = math.copysign(self.min_angular_speed, heading_error)
            # Abranda a rotação nos últimos ~20° para a câmara acompanhar sem overshoot.
            max_rot = (
                min(self.angular_speed, max(self.min_angular_speed, 0.08))
                if abs(heading_error) < 0.35
                else self.angular_speed
            )
            linear_x = 0.0
            angular_z = clamp(pid_out, -max_rot, max_rot)
        else:
            front_blocked = (
                self.front_center_proximity_max >= self.emergency_stop_threshold
                or self.front_proximity_max >= int(self.emergency_stop_threshold * 1.25)
            )
            if front_blocked:
                self._register_front_obstacle_and_replan(target_cell)
                return

            off_center = abs(cte) > self.center_margin_m
            if (
                self._has_straight_corridor_ahead()
                and not off_center
                and abs(heading_error) <= 0.16
            ):
                linear_x = self.fast_linear_speed
            elif off_center:
                # Slow down slightly when drifting toward a cell margin so steering
                # brings the robot cleanly back onto the cell centerline.
                margin_ratio = clamp(abs(cte) / max(0.5 * cell_size_m, 1e-3), 0.0, 1.0)
                linear_x = self.linear_speed * max(0.55, 1.0 - 0.55 * margin_ratio)
            else:
                linear_x = self.linear_speed

            if abs(heading_error) < 0.05:
                angular_z = 0.0
            else:
                steer_cmd = 0.75 * self.angular_kp * heading_error
                angular_z = clamp(steer_cmd, -0.22, 0.22)

        self._send_velocity(linear_x, angular_z)

    # ------------------------------------------------------------------
    # Driver helpers & state snapshot
    # ------------------------------------------------------------------
    def _send_velocity(self, linear_x: float, angular_z: float) -> None:
        self._pending_velocity = (float(linear_x), float(angular_z))
        self._pending_stop = False
        if self.odometry is not None:
            self.odometry.notify_velocity_command(linear_x, angular_z)

    def _queue_stop_robot(self) -> None:
        self._pending_stop = True
        self._pending_velocity = None

    def stop_robot(self) -> None:
        try:
            self.driver.stop_robot()
        except Exception:
            pass

    def _set_led(self, rgb: tuple[int, int, int]) -> None:
        self._pending_led = rgb

    def _pop_pending_driver_commands(
        self,
    ) -> tuple[bool, tuple[float, float] | None, tuple[int, int, int] | None]:
        stop = self._pending_stop
        vel = self._pending_velocity
        led = self._pending_led
        self._pending_stop = False
        self._pending_velocity = None
        self._pending_led = None
        return stop, vel, led

    def _flush_driver_commands(
        self,
        stop: bool,
        velocity: tuple[float, float] | None,
        led: tuple[int, int, int] | None,
    ) -> None:
        if stop:
            self.stop_robot()
        elif velocity is not None:
            try:
                self.driver.set_velocity(velocity[0], velocity[1])
            except Exception:
                logger.exception('Failed to send velocity command to driver')
        if led is not None:
            try:
                self.driver.set_led(led[0], led[1], led[2])
            except Exception:
                pass

    def _set_state(self, new_state: str) -> None:
        if new_state != self.state:
            self.state = new_state
            if new_state == STATE_GOAL_REACHED:
                now = time.monotonic()
                self._goal_blink_end_sec = now + GOAL_BLINK_DURATION_SEC
                self._goal_blink_last_toggle_sec = now
                self._goal_blink_on = True
                self._set_led(LED_GREEN)
            elif new_state == STATE_REPLANNING:
                self._goal_blink_end_sec = None
                self._replan_blink_on = True
                self._replan_blink_last_toggle_sec = time.monotonic()
                self._set_led(LED_YELLOW)
            else:
                self._goal_blink_end_sec = None
                self._replan_blink_on = False
                self._set_led(LED_COLORS.get(new_state, LED_OFF))

    def get_metrics(self) -> dict:
        with self._lock:
            return {
                'state': self.state,
                'maze': self.maze_map.get_grid_copy(),
                'rows': self.maze_map.rows,
                'cols': self.maze_map.cols,
                'cell_size_m': self.maze_map.cell_size_m,
                'start': self.maze_map.start,
                'goal': self.maze_map.goal,
                'dynamic_obstacles': self.maze_map.get_dynamic_obstacles(),
                'path': list(self.current_path),
                'visited_path_cells': set(self.visited_path_cells),
                'trajectory': list(self.trajectory),
                'explored_nodes': (
                    list(self.last_result.explored_nodes) if self.last_result else []
                ),
                'robot_x': self.robot_x,
                'robot_y': self.robot_y,
                'robot_theta': self.robot_theta,
                'have_odom': self.have_odom,
                'path_steps': max(0, len(self.current_path) - 1),
                'expanded_nodes': (
                    self.last_result.expanded_nodes if self.last_result else 0
                ),
                'execution_time_ms': (
                    round(self.last_result.execution_time_ms, 3)
                    if self.last_result
                    else 0.0
                ),
                'replan_count': self.replan_count,
                'waypoint_index': self.waypoint_index,
                'total_waypoints': len(self.current_path),
            }
