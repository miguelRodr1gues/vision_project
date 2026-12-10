#!/usr/bin/env python3
"""Main entry point for Autonomous Thymio Maze Navigation (Windows / native Python).

Runs the physical Thymio II (via thymiodirect) with:
  - Generated 2D virtual maze + A* pathfinding and dynamic IR obstacle replanning
  - Overhead ArUco camera localization (--camera-url ...)
  - Optional --no-odometry flag to use pure ArUco homography without wheel odometry
  - Real-time Pygame maze visualizer
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from thymio_maze.config_loader import DEFAULT_CONFIG_DIR, load_all_configs
from thymio_maze.navigation.mapping import MazeMap
from thymio_maze.navigation.navigation import MazeNavigationController
from thymio_maze.navigation.obstacle_manager import ObstacleManager
from thymio_maze.navigation.vision_localization import VisionLocalizer
from thymio_maze.robot.odometry import ThymioOdometry
from thymio_maze.robot.thymio_driver import ThymioDriver
from thymio_maze.visualization.pygame_visualizer import MazePygameVisualizer
from thymio_maze.visualization.state_bridge import DirectVisualizationBridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Autonomous Thymio II Maze Navigation (Native Python / Windows 11)'
    )
    parser.add_argument(
        '--port',
        type=str,
        default='',
        help='Explicit serial port for Thymio II (e.g. COM3). Leave empty for auto-detection.',
    )
    parser.add_argument(
        '--config-dir',
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help='Directory containing thymio_params.yaml, navigation_params.yaml, vision_params.yaml.',
    )
    parser.add_argument(
        '--use-vision',
        action='store_true',
        default=True,
        help='ArUco overhead camera localization (enabled by default).',
    )
    parser.add_argument(
        '--camera-url',
        type=str,
        default='',
        help='IP camera URL (e.g. http://<IP>:4747/video) or USB webcam index (e.g. 0).',
    )
    parser.add_argument(
        '--no-vision-debug',
        action='store_true',
        help='Disable OpenCV ArUco debug window.',
    )
    parser.add_argument(
        '--no-odometry',
        action='store_true',
        help='Disable wheel odometry fusion and use pure ArUco homography pose.',
    )
    parser.add_argument(
        '--auto-start',
        action='store_true',
        help='Start autonomous navigation immediately upon launch.',
    )
    parser.add_argument(
        '--log-level',
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging verbosity.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    )
    logger = logging.getLogger('thymio_maze.main')

    configs = load_all_configs(args.config_dir)
    drv_cfg = configs['thymio'].get('thymio_driver', {})
    odom_cfg = configs['thymio'].get('thymio_odometry', {})
    map_cfg = configs['navigation'].get('maze_mapping', {})
    obs_cfg = configs['navigation'].get('obstacle_manager', {})
    nav_cfg = configs['navigation'].get('maze_navigation', {})
    vis_cfg = configs['vision'].get('vision_localization', {})

    # 1. Connect to physical Thymio II via thymiodirect
    serial_port = args.port or drv_cfg.get('serial_port', '') or None
    driver = ThymioDriver(
        serial_port=serial_port,
        linear_gain=drv_cfg.get('linear_gain', 500.0),
        angular_gain=drv_cfg.get('angular_gain', 250.0),
        max_motor_target=drv_cfg.get('max_motor_target', 500),
        cmd_vel_timeout=drv_cfg.get('cmd_vel_timeout', 0.5),
        auto_connect=True,
    )

    # 2. Initialize generated maze map, IR obstacle manager, and optional odometry
    maze_map = MazeMap(
        map_source='generate',
        rows=map_cfg.get('rows', 6),
        cols=map_cfg.get('cols', 6),
        extra_paths_ratio=map_cfg.get('extra_paths_ratio', 0.15),
        seed=map_cfg.get('seed', -1),
        cell_size_m=map_cfg.get('cell_size_m', 0.25),
        start=(map_cfg.get('start_row', 0), map_cfg.get('start_col', 0)),
        goal=(map_cfg.get('goal_row', 5), map_cfg.get('goal_col', 5)),
    )

    obstacle_manager = ObstacleManager(
        maze_map=maze_map,
        proximity_threshold=obs_cfg.get('proximity_threshold', 4000),
        confirm_count=obs_cfg.get('confirm_count', 1),
        detection_distance_m=obs_cfg.get('detection_distance_m', 0.02),
    )

    if args.no_odometry:
        odometry = None
        logger.info('Odometry disabled (--no-odometry): using pure ArUco homography pose.')
    else:
        odometry = ThymioOdometry(
            wheel_base=odom_cfg.get('wheel_base', 0.095),
            motor_speed_scale=odom_cfg.get('motor_speed_scale', 0.0004),
            speed_deadband=odom_cfg.get('speed_deadband', 8.0),
            integrate_only_when_commanded=odom_cfg.get('integrate_only_when_commanded', True),
            cmd_active_timeout=odom_cfg.get('cmd_active_timeout', 0.6),
            vision_alpha=odom_cfg.get('vision_alpha', 0.90),
        )

    # 3. Initialize autonomous navigation controller
    controller = MazeNavigationController(
        driver=driver,
        maze_map=maze_map,
        obstacle_manager=obstacle_manager,
        odometry=odometry,
        use_vision=True,
        linear_speed=nav_cfg.get('linear_speed', 0.14),
        fast_linear_speed=nav_cfg.get('fast_linear_speed', 0.18),
        angular_speed=nav_cfg.get('angular_speed', 0.17),
        min_angular_speed=nav_cfg.get('min_angular_speed', 0.075),
        angular_kp=nav_cfg.get('angular_kp', 0.55),
        angular_ki=nav_cfg.get('angular_ki', 0.0),
        angular_kd=nav_cfg.get('angular_kd', 0.20),
        position_tolerance_m=nav_cfg.get('position_tolerance_m', 0.08),
        heading_tolerance_rad=nav_cfg.get('heading_tolerance_rad', 0.16),
        rotate_enter_rad=nav_cfg.get('rotate_enter_rad', 0.30),
        align_confirm_cycles=nav_cfg.get('align_confirm_cycles', 3),
        start_tolerance_m=nav_cfg.get('start_tolerance_m', 0.35),
        pose_timeout_sec=nav_cfg.get('pose_timeout_sec', 1.5),
        emergency_stop_threshold=nav_cfg.get('emergency_stop_threshold', 4000),
        center_kp=nav_cfg.get('center_kp', 0.70),
        center_margin_m=nav_cfg.get('center_margin_m', 0.05),
        control_rate_hz=nav_cfg.get('control_rate_hz', 20.0),
        auto_start=bool(args.auto_start or nav_cfg.get('auto_start', False)),
    )

    # 4. Start ArUco overhead camera localizer
    camera_url = args.camera_url or vis_cfg.get('camera_url', '')
    vision_localizer = VisionLocalizer(
        camera_url=camera_url,
        aruco_dict=vis_cfg.get('aruco_dict', 'DICT_4X4_50'),
        corner_ids=vis_cfg.get('corner_ids', [0, 1, 2, 3]),
        robot_marker_id=vis_cfg.get('robot_marker_id', 10),
        robot_yaw_offset_deg=vis_cfg.get('robot_yaw_offset_deg', 0.0),
        rows=maze_map.rows,
        cols=maze_map.cols,
        cell_size_m=maze_map.cell_size_m,
        corner_margin_cells=vis_cfg.get('corner_margin_cells', 1.0),
        start_row=maze_map.start[0],
        start_col=maze_map.start[1],
        process_rate_hz=vis_cfg.get('process_rate_hz', 30.0),
        show_debug_window=not args.no_vision_debug
        and vis_cfg.get('show_debug_window', True),
        calibration_file=vis_cfg.get('calibration_file', ''),
        on_pose=controller.on_vision_pose,
        on_markers_lost=controller.on_vision_lost,
    )
    vision_localizer.start()

    # 5. Start background navigation loop and Pygame visualizer
    controller.start_background()
    try:
        bridge = DirectVisualizationBridge(controller)
        visualizer = MazePygameVisualizer(bridge=bridge)
        visualizer.run()
    except KeyboardInterrupt:
        logger.info('Interrupted by user.')
    finally:
        controller.stop_background()
        vision_localizer.stop()
        driver.disconnect()


if __name__ == '__main__':
    main()
