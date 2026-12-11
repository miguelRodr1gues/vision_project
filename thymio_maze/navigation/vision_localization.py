"""ArUco overhead camera localization for Thymio II in the maze (ROS-free).

Detects 4 ArUco markers at the outer corners of the maze to compute a planar
homography from image pixels to maze world coordinates (meters), then tracks an
ArUco marker mounted on top of the Thymio II to estimate planar pose (x, y, theta).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Callable

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _get_aruco_dict(dict_name: str):
    dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _create_detector_params():
    if hasattr(cv2.aruco, 'DetectorParameters'):
        return cv2.aruco.DetectorParameters()
    return cv2.aruco.DetectorParameters_create()


def _create_aruco_detector(aruco_dict, detector_params):
    """Create a reusable OpenCV ArucoDetector when supported (OpenCV 4.7+)."""
    if hasattr(cv2.aruco, 'ArucoDetector'):
        return cv2.aruco.ArucoDetector(aruco_dict, detector_params)
    return None


def detect_aruco_markers(
    gray_frame: np.ndarray,
    aruco_dict,
    detector_params,
    detector=None,
):
    """OpenCV 4.5.x and 4.7+ compatible ArUco detection helper."""
    if detector is not None:
        corners, ids, _ = detector.detectMarkers(gray_frame)
    elif hasattr(cv2.aruco, 'ArucoDetector'):
        corners, ids, _ = cv2.aruco.ArucoDetector(
            aruco_dict, detector_params
        ).detectMarkers(gray_frame)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(
            gray_frame, aruco_dict, parameters=detector_params
        )
    return corners, ids


def build_maze_corner_world_points(
    rows: int,
    cols: int,
    cell_size_m: float,
    start_row: int = 0,
    start_col: int = 0,
    corner_margin_cells: float = 0.0,
) -> np.ndarray:
    """World (x, y) coordinates in meters of the 4 outer ArUco corner markers.

    Order: [top_left, top_right, bottom_right, bottom_left].
    """
    margin_m = corner_margin_cells * cell_size_m
    x_left = (-start_col - 0.5) * cell_size_m - margin_m
    x_right = (cols - 1 - start_col + 0.5) * cell_size_m + margin_m
    y_top = (start_row + 0.5) * cell_size_m + margin_m
    y_bottom = (start_row - (rows - 1) - 0.5) * cell_size_m - margin_m

    return np.array(
        [
            [x_left, y_top],
            [x_right, y_top],
            [x_right, y_bottom],
            [x_left, y_bottom],
        ],
        dtype=np.float32,
    )


def estimate_pose_from_frame(
    frame: np.ndarray,
    aruco_dict,
    detector_params,
    corner_ids: list[int],
    robot_marker_id: int,
    world_corners: np.ndarray,
    cached_homography: np.ndarray | None = None,
    yaw_offset_rad: float = 0.0,
    detector=None,
) -> tuple[tuple[float, float, float] | None, np.ndarray | None, dict[int, np.ndarray]]:
    """Detect ArUco markers, update homography if all 4 corners are visible, and
    estimate robot (x, y, theta) in world coordinates.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    corners_list, ids = detect_aruco_markers(
        gray, aruco_dict, detector_params, detector=detector
    )

    detected: dict[int, np.ndarray] = {}
    if ids is not None:
        for idx, marker_id in enumerate(ids.flatten()):
            detected[int(marker_id)] = corners_list[idx][0]

    homography = cached_homography
    all_corners_visible = all(cid in detected for cid in corner_ids)
    if all_corners_visible:
        img_pts = np.array(
            [detected[cid].mean(axis=0) for cid in corner_ids],
            dtype=np.float32,
        )
        if len(img_pts) == 4 and len(world_corners) == 4:
            new_h = cv2.getPerspectiveTransform(img_pts, world_corners)
        else:
            new_h, _ = cv2.findHomography(img_pts, world_corners, cv2.RANSAC, 5.0)
        if new_h is not None:
            homography = new_h

    # Require ALL 4 corner IDs AND the robot marker ID to be visible in the current frame.
    if not all_corners_visible or homography is None or robot_marker_id not in detected:
        return None, homography, detected

    rc = detected[robot_marker_id]
    center_px = rc.mean(axis=0)
    front_px = 0.5 * (rc[0] + rc[1])

    pts_px = np.array([[center_px, front_px]], dtype=np.float32)
    pts_world = cv2.perspectiveTransform(pts_px, homography)[0]

    rx, ry = float(pts_world[0][0]), float(pts_world[0][1])
    fx, fy = float(pts_world[1][0]), float(pts_world[1][1])
    theta = math.atan2(fy - ry, fx - rx) + yaw_offset_rad
    theta = math.atan2(math.sin(theta), math.cos(theta))

    return (rx, ry, theta), homography, detected


class VisionLocalizer:
    """Background ArUco overhead camera localizer with thread-safe pose access."""

    def __init__(
        self,
        camera_url: str = '',
        aruco_dict: str = 'DICT_4X4_50',
        corner_ids: list[int] | None = None,
        robot_marker_id: int = 10,
        robot_yaw_offset_deg: float = 0.0,
        rows: int = 6,
        cols: int = 6,
        cell_size_m: float = 0.25,
        corner_margin_cells: float = 1.0,
        start_row: int = 0,
        start_col: int = 0,
        process_rate_hz: float = 45.0,
        show_debug_window: bool = True,
        calibration_file: str = '',
        on_pose: Callable[[float, float, float, float], None] | None = None,
        on_markers_lost: Callable[[], None] | None = None,
    ) -> None:
        self.camera_url = str(camera_url)
        self.corner_ids = [int(v) for v in (corner_ids or [0, 1, 2, 3])]
        self.robot_marker_id = int(robot_marker_id)
        self.yaw_offset_rad = math.radians(float(robot_yaw_offset_deg))
        self.rows = int(rows)
        self.cols = int(cols)
        self.cell_size_m = float(cell_size_m)
        self.start_row = int(start_row)
        self.start_col = int(start_col)
        self.goal_row = self.rows - 1
        self.goal_col = self.cols - 1
        self.process_rate_hz = max(1.0, float(process_rate_hz))
        self.show_debug_window = bool(show_debug_window)
        self.calibration_file = str(calibration_file).strip()
        self._on_pose = on_pose
        self._on_markers_lost = on_markers_lost

        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs: np.ndarray | None = None
        self._undistort_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._undistort_size: tuple[int, int] | None = None
        if self.calibration_file:
            self._load_calibration(self.calibration_file)

        self.aruco_dict = _get_aruco_dict(aruco_dict)
        self.detector_params = _create_detector_params()
        self._aruco_detector = _create_aruco_detector(
            self.aruco_dict, self.detector_params
        )
        self.world_corners = build_maze_corner_world_points(
            self.rows,
            self.cols,
            self.cell_size_m,
            self.start_row,
            self.start_col,
            float(corner_margin_cells),
        )
        self.maze_inner_world_corners = build_maze_corner_world_points(
            self.rows,
            self.cols,
            self.cell_size_m,
            self.start_row,
            self.start_col,
            0.0,
        )
        self.homography: np.ndarray | None = None
        self._inv_homography: np.ndarray | None = None
        self._inv_homography_src: np.ndarray | None = None
        self._debug_window_initialized = False

        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_processed_seq = 0
        self._new_frame_event = threading.Event()

        self._pose_lock = threading.Lock()
        self._latest_pose: tuple[float, float, float] | None = None
        self._latest_pose_time: float | None = None

        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._process_thread: threading.Thread | None = None
        self._warned_no_frame = False
        self._last_debug_draw_time = 0.0
        self._debug_min_interval = 1.0 / 20.0

    def start(self) -> None:
        if not self.camera_url:
            logger.error(
                'camera_url is empty. Pass --camera-url http://<IP>:4747/video or a webcam index like 0.'
            )
            return

        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, name='vision-capture', daemon=True
        )
        self._process_thread = threading.Thread(
            target=self._process_loop, name='vision-process', daemon=True
        )
        self._capture_thread.start()
        self._process_thread.start()
        logger.info(
            'Vision localization capturing "%s" (corners=%s, robot_id=%d).',
            self.camera_url,
            self.corner_ids,
            self.robot_marker_id,
        )

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.5)
        if self._process_thread is not None and self._process_thread.is_alive():
            self._process_thread.join(timeout=1.5)

    def get_latest_pose(self) -> tuple[tuple[float, float, float] | None, float | None]:
        with self._pose_lock:
            return self._latest_pose, self._latest_pose_time

    def _load_calibration(self, path: str) -> None:
        """Load optional camera intrinsics (.npz or .yaml) for lens undistortion."""
        try:
            if path.lower().endswith('.npz'):
                data = np.load(path)
                cam_mtx = np.asarray(data['camera_matrix'], dtype=np.float64)
                dist = np.asarray(data['dist_coeffs'], dtype=np.float64)
            else:
                import yaml

                with open(path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f) or {}
                cam_mtx = np.asarray(data['camera_matrix'], dtype=np.float64)
                dist = np.asarray(data['dist_coeffs'], dtype=np.float64)
            self._camera_matrix = cam_mtx
            self._dist_coeffs = dist
            logger.info('Loaded camera calibration from "%s".', path)
        except Exception as exc:
            logger.warning('Could not load camera calibration "%s": %s', path, exc)
            self._camera_matrix = None
            self._dist_coeffs = None

    def _undistort_if_calibrated(self, frame: np.ndarray) -> np.ndarray:
        """Apply cached fast lens undistortion remap when calibration is loaded."""
        if self._camera_matrix is None or self._dist_coeffs is None:
            return frame
        h, w = frame.shape[:2]
        if self._undistort_maps is None or self._undistort_size != (w, h):
            new_mtx, _ = cv2.getOptimalNewCameraMatrix(
                self._camera_matrix, self._dist_coeffs, (w, h), 0, (w, h)
            )
            map1, map2 = cv2.initUndistortRectifyMap(
                self._camera_matrix,
                self._dist_coeffs,
                None,
                new_mtx,
                (w, h),
                cv2.CV_16SC2,
            )
            self._undistort_maps = (map1, map2)
            self._undistort_size = (w, h)
        return cv2.remap(frame, self._undistort_maps[0], self._undistort_maps[1], cv2.INTER_LINEAR)

    def _open_capture(self) -> cv2.VideoCapture:
        if self.camera_url.isdigit():
            cam_index = int(self.camera_url)
            if os.name == 'nt':
                cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
            else:
                cap = cv2.VideoCapture(cam_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        # Reduce FFmpeg internal buffering for IP/HTTP/RTSP camera streams.
        os.environ.setdefault(
            'OPENCV_FFMPEG_CAPTURE_OPTIONS',
            'fflags;nobuffer|flags;low_delay',
        )
        cap = cv2.VideoCapture(self.camera_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        """Continuously drain the camera stream so the latest frame is always fresh."""
        while not self._stop_event.is_set():
            cap = self._open_capture()
            if not cap.isOpened():
                cap.release()
                self._stop_event.wait(0.5)
                continue
            while not self._stop_event.is_set() and cap.isOpened():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                with self._frame_lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                self._new_frame_event.set()
            cap.release()
            if self._on_markers_lost is not None:
                self._on_markers_lost()
            self._stop_event.wait(0.3)

    def _process_loop(self) -> None:
        min_period = 1.0 / self.process_rate_hz
        try:
            while not self._stop_event.is_set():
                # Wake immediately when a new frame arrives instead of polling.
                self._new_frame_event.wait(timeout=0.05)
                self._new_frame_event.clear()
                if self._stop_event.is_set():
                    break
                t0 = time.monotonic()
                self._process_once()
                remaining = min_period - (time.monotonic() - t0)
                if remaining > 0.0:
                    self._stop_event.wait(remaining)
        finally:
            if self.show_debug_window:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

    def _process_once(self) -> None:
        with self._frame_lock:
            if self._latest_frame is None or self._frame_seq == self._last_processed_seq:
                frame = None
            else:
                # Capture thread replaces _latest_frame rather than mutating it,
                # so taking the reference avoids an extra full-frame copy.
                frame = self._latest_frame
                self._last_processed_seq = self._frame_seq

        if frame is None:
            if self._frame_seq == 0 and not self._warned_no_frame:
                logger.warning('Waiting for frames from camera stream...')
                self._warned_no_frame = True
            if self.show_debug_window:
                cv2.waitKey(1)
            return
        self._warned_no_frame = False

        h, w = frame.shape[:2]
        if w > 640:
            scale = 640.0 / w
            frame = cv2.resize(
                frame, (640, int(h * scale)), interpolation=cv2.INTER_LINEAR
            )
        frame = self._undistort_if_calibrated(frame)

        pose, self.homography, detected = estimate_pose_from_frame(
            frame=frame,
            aruco_dict=self.aruco_dict,
            detector_params=self.detector_params,
            corner_ids=self.corner_ids,
            robot_marker_id=self.robot_marker_id,
            world_corners=self.world_corners,
            cached_homography=self.homography,
            yaw_offset_rad=self.yaw_offset_rad,
            detector=self._aruco_detector,
        )

        if pose is not None:
            now = time.monotonic()
            with self._pose_lock:
                self._latest_pose = pose
                self._latest_pose_time = now
            if self._on_pose is not None:
                self._on_pose(pose[0], pose[1], pose[2], now)
        elif self._on_markers_lost is not None:
            self._on_markers_lost()

        if self.show_debug_window:
            now = time.monotonic()
            if (now - self._last_debug_draw_time) >= self._debug_min_interval:
                self._last_debug_draw_time = now
                self._draw_debug(frame, detected, pose)
            else:
                cv2.waitKey(1)

    def _draw_debug(
        self,
        frame: np.ndarray,
        detected: dict[int, np.ndarray],
        pose: tuple[float, float, float] | None,
    ) -> None:
        vis = frame if frame.flags.writeable else frame.copy()
        for mid, pts in detected.items():
            pts_i = pts.astype(int)
            color = (0, 220, 0) if mid in self.corner_ids else (255, 160, 0)
            cv2.polylines(vis, [pts_i], True, color, 2)
            center = pts_i.mean(axis=0).astype(int)
            cv2.putText(
                vis,
                f'ID {mid}',
                (int(center[0]) - 18, int(center[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        all_corners_visible = all(cid in detected for cid in self.corner_ids)
        if all_corners_visible:
            poly = np.array(
                [detected[cid].mean(axis=0) for cid in self.corner_ids], dtype=int
            )
            cv2.polylines(vis, [poly], True, (0, 255, 0), 2)

        if all_corners_visible and self.homography is not None:
            try:
                if self._inv_homography_src is not self.homography:
                    self._inv_homography = np.linalg.inv(self.homography)
                    self._inv_homography_src = self.homography
                inv_h = self._inv_homography
                inner_pts = self.maze_inner_world_corners.reshape(1, 4, 2)
                inner_px = cv2.perspectiveTransform(inner_pts, inv_h)[0].astype(int)
                cv2.polylines(vis, [inner_px], True, (255, 220, 0), 2)

                goal_x = (self.goal_col - self.start_col) * self.cell_size_m
                goal_y = (self.start_row - self.goal_row) * self.cell_size_m
                key_world = np.array(
                    [[[0.0, 0.0], [0.35, 0.0], [goal_x, goal_y]]],
                    dtype=np.float32,
                )
                key_px = cv2.perspectiveTransform(key_world, inv_h)[0]
                sx, sy = int(key_px[0][0]), int(key_px[0][1])
                start_rad_px = max(
                    16, int(math.hypot(key_px[1][0] - sx, key_px[1][1] - sy))
                )
                gx, gy = int(key_px[2][0]), int(key_px[2][1])

                # START em laranja (BGR)
                cv2.circle(vis, (sx, sy), start_rad_px, (0, 140, 255), 2)
                cv2.circle(vis, (sx, sy), 7, (0, 165, 255), -1)
                cv2.putText(
                    vis,
                    f'START ({self.start_row},{self.start_col})',
                    (sx + 10, sy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 140, 255),
                    2,
                )

                # END em roxo (BGR)
                cv2.circle(vis, (gx, gy), 14, (234, 51, 147), 2)
                cv2.circle(vis, (gx, gy), 7, (234, 51, 147), -1)
                cv2.putText(
                    vis,
                    f'END ({self.goal_row},{self.goal_col})',
                    (gx - 95, gy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (234, 51, 147),
                    2,
                )
            except np.linalg.LinAlgError:
                pass

        missing_corners = [cid for cid in self.corner_ids if cid not in detected]
        robot_missing = self.robot_marker_id not in detected
        if pose is not None:
            status = (
                f'Robot: x={pose[0]:.2f}m y={pose[1]:.2f}m '
                f'th={math.degrees(pose[2]):.0f}deg'
            )
            status_color = (0, 255, 255)
        else:
            missing_parts = []
            if missing_corners:
                missing_parts.append(f'cantos {missing_corners}')
            if robot_missing:
                missing_parts.append(f'Thymio ID {self.robot_marker_id}')
            status = f'PARADO - faltam: {", ".join(missing_parts)}'
            status_color = (0, 0, 255)
        cv2.putText(
            vis, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2
        )
        window_name = 'ArUco Vision Localization'
        if not self._debug_window_initialized:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            vh, vw = vis.shape[:2]
            target_w = 960
            target_h = int(round(vh * (target_w / max(1, vw))))
            cv2.resizeWindow(window_name, target_w, target_h)
            self._debug_window_initialized = True
        cv2.imshow(window_name, vis)
        cv2.waitKey(1)
