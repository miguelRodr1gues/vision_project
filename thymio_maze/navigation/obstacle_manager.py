"""Physical obstacle detection and registration manager for Thymio II (ROS-free).

Preserves the 5 front horizontal IR sensor projection angles, confirmation hit
counter with decay, and grid cell registration logic from the original ROS 2
obstacle_manager node.
"""

from __future__ import annotations

import logging
import math

from thymio_maze.navigation.mapping import (
    DEFAULT_START,
    FREE,
    MazeMap,
    Position,
    world_to_grid,
)

logger = logging.getLogger(__name__)

# Approximate mounting angles (radians) of the 5 front Thymio II horizontal IR sensors
# Index 0 = far-left, 1 = mid-left, 2 = center, 3 = mid-right, 4 = far-right
FRONT_SENSOR_ANGLES_RAD: tuple[float, ...] = (
    math.radians(40.0),
    math.radians(20.0),
    0.0,
    math.radians(-20.0),
    math.radians(-40.0),
)


def project_obstacle_cell(
    robot_x: float,
    robot_y: float,
    robot_theta: float,
    sensor_angle_rad: float,
    detection_distance_m: float,
    cell_size_m: float,
    start: Position = DEFAULT_START,
) -> Position:
    """Project a proximity sensor hit in world coordinates onto a maze cell."""
    world_angle = robot_theta + sensor_angle_rad
    hit_x = robot_x + detection_distance_m * math.cos(world_angle)
    hit_y = robot_y + detection_distance_m * math.sin(world_angle)
    return world_to_grid(hit_x, hit_y, cell_size_m, start)


class ObstacleManager:
    """Detects physical obstacles from Thymio IR sensors and registers them in MazeMap."""

    def __init__(
        self,
        maze_map: MazeMap,
        proximity_threshold: int = 1500,
        confirm_count: int = 2,
        detection_distance_m: float = 0.14,
    ) -> None:
        self.maze_map = maze_map
        self.proximity_threshold = int(proximity_threshold)
        self.confirm_count = max(1, int(confirm_count))
        self.detection_distance_m = float(detection_distance_m)

        # Candidate hit counter for noise filtering: cell -> consecutive count
        self._hit_counts: dict[Position, int] = {}

    def update_from_proximity(
        self,
        proximity: list[int],
        robot_x: float,
        robot_y: float,
        robot_theta: float,
    ) -> set[Position]:
        """Process 5 front IR readings and return any newly confirmed obstacle cells."""
        if len(proximity) < 5:
            return set()

        base_grid = self.maze_map.get_grid_copy()
        rows = self.maze_map.rows
        cols = self.maze_map.cols
        cell_size_m = self.maze_map.cell_size_m
        start = self.maze_map.start

        robot_cell = world_to_grid(robot_x, robot_y, cell_size_m, start)
        seen_this_cycle: set[Position] = set()
        newly_confirmed: set[Position] = set()

        for idx, sensor_angle in enumerate(FRONT_SENSOR_ANGLES_RAD):
            reading = int(proximity[idx])
            if reading < self.proximity_threshold:
                continue

            proj_dist = max(self.detection_distance_m, 0.65 * cell_size_m)
            cell = project_obstacle_cell(
                robot_x=robot_x,
                robot_y=robot_y,
                robot_theta=robot_theta,
                sensor_angle_rad=sensor_angle,
                detection_distance_m=proj_dist,
                cell_size_m=cell_size_m,
                start=start,
            )

            r, c = cell
            if not (0 <= r < rows and 0 <= c < cols):
                continue
            if cell == robot_cell:
                continue
            if base_grid[r][c] != FREE:
                continue

            seen_this_cycle.add(cell)

        # Decay unseen candidate counts, increment seen candidates
        for cell in list(self._hit_counts.keys()):
            if cell not in seen_this_cycle:
                self._hit_counts[cell] = max(0, self._hit_counts[cell] - 1)
                if self._hit_counts[cell] == 0:
                    del self._hit_counts[cell]

        for cell in seen_this_cycle:
            count = self._hit_counts.get(cell, 0) + 1
            self._hit_counts[cell] = count
            if count >= self.confirm_count:
                if self.maze_map.add_dynamic_obstacle(cell):
                    newly_confirmed.add(cell)
                    logger.info('Confirmed physical obstacle at cell %s.', cell)

        return newly_confirmed

    def clear(self) -> None:
        self._hit_counts.clear()
        self.maze_map.clear_dynamic_obstacles()
