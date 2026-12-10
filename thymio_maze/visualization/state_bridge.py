"""Thread-safe direct Python bridge between MazeNavigationController and Pygame.

Replaces the ROS 2 ros_interface.py node while keeping the exact same
VisualizationState schema and action methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from thymio_maze.navigation.mapping import MazeGrid, Position
from thymio_maze.navigation.navigation import MazeNavigationController


@dataclass
class VisualizationState:
    """Thread-safe snapshot of the system state rendered by Pygame."""

    maze: MazeGrid = field(default_factory=list)
    rows: int = 0
    cols: int = 0
    cell_size_m: float = 0.25
    start: Position = (0, 0)
    goal: Position = (5, 5)

    dynamic_obstacles: set[Position] = field(default_factory=set)
    path: list[Position] = field(default_factory=list)
    visited_path_cells: set[Position] = field(default_factory=set)
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    explored_nodes: list[Position] = field(default_factory=list)

    robot_x: float = 0.0
    robot_y: float = 0.0
    robot_theta: float = 0.0
    have_odom: bool = False

    nav_state: str = 'WAITING FOR MAP'
    path_steps: int = 0
    expanded_nodes: int = 0
    execution_time_ms: float = 0.0
    replan_count: int = 0
    waypoint_index: int = 0
    total_waypoints: int = 0


class DirectVisualizationBridge:
    """Direct in-process interface connecting Pygame UI to MazeNavigationController."""

    def __init__(self, controller: MazeNavigationController) -> None:
        self._controller = controller

    def get_state_snapshot(self) -> VisualizationState:
        m = self._controller.get_metrics()
        return VisualizationState(
            maze=m['maze'],
            rows=m['rows'],
            cols=m['cols'],
            cell_size_m=m['cell_size_m'],
            start=m['start'],
            goal=m['goal'],
            dynamic_obstacles=m['dynamic_obstacles'],
            path=m['path'],
            visited_path_cells=m.get('visited_path_cells', set()),
            trajectory=m.get('trajectory', []),
            explored_nodes=m['explored_nodes'],
            robot_x=m['robot_x'],
            robot_y=m['robot_y'],
            robot_theta=m['robot_theta'],
            have_odom=m['have_odom'],
            nav_state=m['state'],
            path_steps=m['path_steps'],
            expanded_nodes=m['expanded_nodes'],
            execution_time_ms=m['execution_time_ms'],
            replan_count=m['replan_count'],
            waypoint_index=m['waypoint_index'],
            total_waypoints=m['total_waypoints'],
        )

    def request_start_navigation(self) -> None:
        self._controller.start_navigation()

    def request_stop_navigation(self) -> None:
        self._controller.stop_navigation()

    def request_replan(self) -> None:
        self._controller.replan()

    def request_regenerate_map(self) -> None:
        self._controller.regenerate_map()
