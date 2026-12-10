"""Real-time responsive Pygame visualizer for Autonomous Thymio Maze Navigation (ROS-free).

Preserves the exact visual layout, colors, metrics, and controls of the original
ROS 2 visualizer while reading state directly via DirectVisualizationBridge.
"""

from __future__ import annotations

import math

import pygame

from thymio_maze.navigation.mapping import Position, WALL
from thymio_maze.visualization.state_bridge import (
    DirectVisualizationBridge,
    VisualizationState,
)

# Cores do labirinto
COLOR_WALL = (0, 0, 0)
COLOR_FREE = (255, 255, 255)
COLOR_START = (249, 115, 22)
COLOR_GOAL = (147, 51, 234)
COLOR_VISITED = (22, 163, 74)
COLOR_EXPLORED = (254, 240, 138)
COLOR_PATH = (37, 99, 235)
COLOR_TRAJECTORY = (15, 118, 110)
COLOR_OBSTACLE = (239, 68, 68)
COLOR_ROBOT = (14, 165, 233)
COLOR_ROBOT_OUTLINE = (12, 74, 110)
COLOR_ROBOT_HEADING = (255, 255, 255)
COLOR_GRID_LINE = (226, 232, 240)
COLOR_GRID_BORDER = (148, 163, 184)

# Paleta da interface (dashboard claro moderno)
COLOR_CANVAS = (241, 245, 249)
COLOR_CARD = (255, 255, 255)
COLOR_CARD_SHADOW = (226, 232, 240)
COLOR_CARD_BORDER = (203, 213, 225)
COLOR_METRIC_BG = (248, 250, 252)

COLOR_BUTTON_PRIMARY = (37, 99, 235)
COLOR_BUTTON_PRIMARY_HOVER = (29, 78, 216)
COLOR_BUTTON_PRIMARY_KEY = (59, 130, 246)

COLOR_BUTTON_DANGER = (220, 38, 38)
COLOR_BUTTON_DANGER_HOVER = (185, 28, 28)
COLOR_BUTTON_DANGER_KEY = (239, 68, 68)

COLOR_BUTTON_SECONDARY = (255, 255, 255)
COLOR_BUTTON_SECONDARY_HOVER = (241, 245, 249)
COLOR_BUTTON_SECONDARY_BORDER = (203, 213, 225)
COLOR_BUTTON_SECONDARY_KEY = (226, 232, 240)

COLOR_TEXT_PRIMARY = (15, 23, 42)
COLOR_TEXT_SECONDARY = (100, 116, 139)
COLOR_TEXT_WHITE = (255, 255, 255)

STATE_BADGE_COLORS: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    'WAITING FOR MAP': ((226, 232, 240), (71, 85, 105)),
    'IDLE': ((219, 234, 254), (29, 78, 216)),
    'WAITING FOR START': ((254, 243, 199), (180, 83, 9)),
    'NAVIGATING': ((224, 242, 254), (3, 105, 161)),
    'OBSTACLE DETECTED': ((254, 226, 226), (185, 28, 28)),
    'REPLANNING': ((254, 243, 199), (180, 83, 9)),
    'GOAL REACHED': ((220, 252, 231), (21, 128, 61)),
    'BLOCKED': ((254, 226, 226), (185, 28, 28)),
}

DEFAULT_WINDOW_WIDTH = 1000
DEFAULT_WINDOW_HEIGHT = 680
MIN_WINDOW_WIDTH = 780
MIN_WINDOW_HEIGHT = 600
OUTER_PADDING = 24
CARD_PADDING = 14
SIDEBAR_GAP = 22
MIN_SIDEBAR_WIDTH = 285
MAX_SIDEBAR_WIDTH = 360
FPS = 60


class MazePygameVisualizer:
    """Renderiza o estado do labirinto e do robô em tempo real com layout responsivo."""

    def __init__(
        self,
        bridge: DirectVisualizationBridge,
        title: str = 'Autonomous Navigation With Real Obstacles (Thymio Direct)',
    ) -> None:
        self.bridge = bridge
        self.title = title

        self.window_width = DEFAULT_WINDOW_WIDTH
        self.window_height = DEFAULT_WINDOW_HEIGHT

        self.maze_card_rect = pygame.Rect(0, 0, 0, 0)
        self.grid_area_rect = pygame.Rect(0, 0, 0, 0)
        self.sidebar_rect = pygame.Rect(0, 0, 0, 0)
        self.nav_button_rect = pygame.Rect(0, 0, 0, 0)
        self.generate_button_rect = pygame.Rect(0, 0, 0, 0)
        self.state_badge_rect = pygame.Rect(0, 0, 0, 0)

        self._update_layout(self.window_width, self.window_height)

        self._title_font: pygame.font.Font | None = None
        self._subtitle_font: pygame.font.Font | None = None
        self._section_font: pygame.font.Font | None = None
        self._button_font: pygame.font.Font | None = None
        self._keycap_font: pygame.font.Font | None = None
        self._metric_label_font: pygame.font.Font | None = None
        self._metric_value_font: pygame.font.Font | None = None
        self._legend_font: pygame.font.Font | None = None
        self._cell_badge_font: pygame.font.Font | None = None
        self._state_badge_font: pygame.font.Font | None = None

    def _update_layout(self, width: int, height: int) -> None:
        self.window_width = max(MIN_WINDOW_WIDTH, int(width))
        self.window_height = max(MIN_WINDOW_HEIGHT, int(height))

        sidebar_w = max(
            MIN_SIDEBAR_WIDTH,
            min(MAX_SIDEBAR_WIDTH, int(self.window_width * 0.28)),
        )
        card_height = self.window_height - 2 * OUTER_PADDING
        maze_card_w = (
            self.window_width - 2 * OUTER_PADDING - SIDEBAR_GAP - sidebar_w
        )

        self.maze_card_rect = pygame.Rect(
            OUTER_PADDING,
            OUTER_PADDING,
            maze_card_w,
            card_height,
        )
        self.grid_area_rect = pygame.Rect(
            self.maze_card_rect.left + CARD_PADDING,
            self.maze_card_rect.top + CARD_PADDING,
            max(100, self.maze_card_rect.width - 2 * CARD_PADDING),
            max(100, self.maze_card_rect.height - 2 * CARD_PADDING),
        )

        sidebar_x = self.maze_card_rect.right + SIDEBAR_GAP
        self.sidebar_rect = pygame.Rect(
            sidebar_x,
            OUTER_PADDING,
            sidebar_w,
            card_height,
        )

        pad_x = self.sidebar_rect.left + 18
        inner_w = self.sidebar_rect.width - 36
        top_y = self.sidebar_rect.top + 18

        self.nav_button_rect = pygame.Rect(pad_x, top_y, inner_w, 42)
        self.generate_button_rect = pygame.Rect(
            pad_x, self.nav_button_rect.bottom + 10, inner_w, 40
        )
        self.state_badge_rect = pygame.Rect(
            pad_x, self.generate_button_rect.bottom + 14, inner_w, 28
        )

    def run(self) -> None:
        pygame.init()
        try:
            screen = pygame.display.set_mode(
                (self.window_width, self.window_height), pygame.RESIZABLE
            )
            pygame.display.set_caption(self.title)
            self._init_fonts()
            clock = pygame.time.Clock()

            running = True
            while running:
                state = self.bridge.get_state_snapshot()
                for event in pygame.event.get():
                    if event.type == pygame.VIDEORESIZE:
                        new_w = max(MIN_WINDOW_WIDTH, event.w)
                        new_h = max(MIN_WINDOW_HEIGHT, event.h)
                        screen = pygame.display.set_mode(
                            (new_w, new_h), pygame.RESIZABLE
                        )
                        self._update_layout(new_w, new_h)
                        continue
                    if not self._handle_event(event, state):
                        running = False

                self.render(screen, state, pygame.mouse.get_pos())
                pygame.display.flip()
                clock.tick(FPS)
        finally:
            pygame.quit()

    def _init_fonts(self) -> None:
        family = 'segoeui,dejavusans,arial,sans-serif'
        self._title_font = pygame.font.SysFont(family, 20, bold=True)
        self._subtitle_font = pygame.font.SysFont(family, 12)
        self._section_font = pygame.font.SysFont(family, 11, bold=True)
        self._button_font = pygame.font.SysFont(family, 14, bold=True)
        self._keycap_font = pygame.font.SysFont(family, 11, bold=True)
        self._metric_label_font = pygame.font.SysFont(family, 11)
        self._metric_value_font = pygame.font.SysFont(family, 18, bold=True)
        self._legend_font = pygame.font.SysFont(family, 13)
        self._cell_badge_font = pygame.font.SysFont(family, 16, bold=True)
        self._state_badge_font = pygame.font.SysFont(family, 12, bold=True)

    def _handle_event(
        self, event: pygame.event.Event, state: VisualizationState
    ) -> bool:
        if event.type == pygame.QUIT:
            return False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return False
            if event.key == pygame.K_SPACE:
                self._toggle_navigation(state)
            elif event.key == pygame.K_p:
                self.bridge.request_replan()
            elif event.key == pygame.K_r:
                self.bridge.request_regenerate_map()

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.nav_button_rect.collidepoint(event.pos):
                self._toggle_navigation(state)
            elif self.generate_button_rect.collidepoint(event.pos):
                self.bridge.request_regenerate_map()

        return True

    def _toggle_navigation(self, state: VisualizationState) -> None:
        if state.nav_state in ('NAVIGATING', 'WAITING_FOR_START'):
            self.bridge.request_stop_navigation()
        else:
            self.bridge.request_start_navigation()

    def _compute_cell_geometry(
        self, state: VisualizationState
    ) -> tuple[int, int, int, int, int]:
        rows = max(1, state.rows)
        cols = max(1, state.cols)
        cell_size = max(
            8,
            min(
                self.grid_area_rect.width // cols,
                self.grid_area_rect.height // rows,
            ),
        )
        grid_w = cols * cell_size
        grid_h = rows * cell_size
        origin_x = self.grid_area_rect.left + (self.grid_area_rect.width - grid_w) // 2
        origin_y = self.grid_area_rect.top + (self.grid_area_rect.height - grid_h) // 2
        return origin_x, origin_y, cell_size, grid_w, grid_h

    def render(
        self,
        surface: pygame.Surface,
        state: VisualizationState,
        mouse_pos: tuple[int, int],
    ) -> None:
        if self._title_font is None:
            self._init_fonts()

        surf_w, surf_h = surface.get_size()
        if surf_w != self.window_width or surf_h != self.window_height:
            self._update_layout(surf_w, surf_h)

        surface.fill(COLOR_CANVAS)
        self._draw_card(surface, self.maze_card_rect)
        self._draw_maze(surface, state)
        self._draw_sidebar(surface, state, mouse_pos)

    def _draw_card(self, surface: pygame.Surface, rect: pygame.Rect) -> None:
        shadow_rect = rect.move(0, 4)
        pygame.draw.rect(surface, COLOR_CARD_SHADOW, shadow_rect, border_radius=14)
        pygame.draw.rect(surface, COLOR_CARD, rect, border_radius=14)
        pygame.draw.rect(surface, COLOR_CARD_BORDER, rect, 1, border_radius=14)

    def _draw_maze(
        self, surface: pygame.Surface, state: VisualizationState
    ) -> None:
        if not state.maze or state.rows == 0 or state.cols == 0:
            assert self._title_font is not None
            msg = self._title_font.render(
                'A aguardar mapa...', True, COLOR_TEXT_SECONDARY
            )
            surface.blit(msg, msg.get_rect(center=self.maze_card_rect.center))
            return

        origin_x, origin_y, cell_size, grid_w, grid_h = self._compute_cell_geometry(
            state
        )
        path_cells: set[Position] = set(state.path)
        explored_cells: set[Position] = set(state.explored_nodes)

        for row_idx, row in enumerate(state.maze):
            for col_idx, cell in enumerate(row):
                pos = (row_idx, col_idx)
                rect = pygame.Rect(
                    origin_x + col_idx * cell_size,
                    origin_y + row_idx * cell_size,
                    cell_size,
                    cell_size,
                )

                if pos == state.start:
                    color = COLOR_START
                elif pos == state.goal:
                    color = COLOR_GOAL
                elif pos in state.dynamic_obstacles:
                    color = COLOR_OBSTACLE
                elif pos in state.visited_path_cells:
                    color = COLOR_VISITED
                elif pos in path_cells:
                    color = COLOR_PATH
                elif pos in explored_cells:
                    color = COLOR_EXPLORED
                elif cell == WALL:
                    color = COLOR_WALL
                else:
                    color = COLOR_FREE

                pygame.draw.rect(surface, color, rect)

        self._draw_grid_lines(
            surface, origin_x, origin_y, cell_size, grid_w, grid_h, state
        )
        self._draw_endpoint_markers(surface, origin_x, origin_y, cell_size, state)
        self._draw_trajectory(surface, origin_x, origin_y, cell_size, state)
        self._draw_robot(surface, origin_x, origin_y, cell_size, state)

    def _draw_grid_lines(
        self,
        surface: pygame.Surface,
        left: int,
        top: int,
        cell_size: int,
        grid_w: int,
        grid_h: int,
        state: VisualizationState,
    ) -> None:
        right = left + grid_w
        bottom = top + grid_h

        for col in range(1, state.cols):
            x = left + col * cell_size
            pygame.draw.line(surface, COLOR_GRID_LINE, (x, top), (x, bottom), 1)
        for row in range(1, state.rows):
            y = top + row * cell_size
            pygame.draw.line(surface, COLOR_GRID_LINE, (left, y), (right, y), 1)

        pygame.draw.rect(
            surface, COLOR_GRID_BORDER, pygame.Rect(left, top, grid_w, grid_h), 1
        )

    def _draw_endpoint_markers(
        self,
        surface: pygame.Surface,
        origin_x: int,
        origin_y: int,
        cell_size: int,
        state: VisualizationState,
    ) -> None:
        assert self._cell_badge_font is not None
        half = cell_size // 2

        for pos, color, symbol in (
            (state.start, COLOR_START, 'S'),
            (state.goal, COLOR_GOAL, 'G'),
        ):
            if not (0 <= pos[0] < state.rows and 0 <= pos[1] < state.cols):
                continue
            cell_rect = pygame.Rect(
                origin_x + pos[1] * cell_size + 1,
                origin_y + pos[0] * cell_size + 1,
                cell_size - 2,
                cell_size - 2,
            )
            pygame.draw.rect(surface, color, cell_rect)
            center = (
                origin_x + pos[1] * cell_size + half,
                origin_y + pos[0] * cell_size + half,
            )
            label = self._cell_badge_font.render(symbol, True, COLOR_TEXT_WHITE)
            surface.blit(label, label.get_rect(center=center))

    def _draw_trajectory(
        self,
        surface: pygame.Surface,
        origin_x: int,
        origin_y: int,
        cell_size: int,
        state: VisualizationState,
    ) -> None:
        if state.cell_size_m <= 0.0 or len(state.trajectory) < 2:
            return
        points = []
        for wx, wy in state.trajectory:
            col_f = state.start[1] + (wx / state.cell_size_m)
            row_f = state.start[0] - (wy / state.cell_size_m)
            px = int(origin_x + (col_f + 0.5) * cell_size)
            py = int(origin_y + (row_f + 0.5) * cell_size)
            points.append((px, py))
        pygame.draw.lines(surface, COLOR_TRAJECTORY, False, points, max(2, cell_size // 20))

    def _draw_robot(
        self,
        surface: pygame.Surface,
        origin_x: int,
        origin_y: int,
        cell_size: int,
        state: VisualizationState,
    ) -> None:
        if state.cell_size_m <= 0.0:
            return
        col_f = state.start[1] + (state.robot_x / state.cell_size_m)
        row_f = state.start[0] - (state.robot_y / state.cell_size_m)

        px = int(origin_x + (col_f + 0.5) * cell_size)
        py = int(origin_y + (row_f + 0.5) * cell_size)
        radius = max(7, int(cell_size * 0.34))

        pygame.draw.circle(surface, COLOR_ROBOT, (px, py), radius)
        pygame.draw.circle(surface, COLOR_ROBOT_OUTLINE, (px, py), radius, 2)

        tip_x = px + int(math.cos(state.robot_theta) * (radius + 5))
        tip_y = py - int(math.sin(state.robot_theta) * (radius + 5))
        pygame.draw.line(surface, COLOR_ROBOT_HEADING, (px, py), (tip_x, tip_y), 3)
        pygame.draw.circle(surface, COLOR_ROBOT_OUTLINE, (tip_x, tip_y), 3)

    def _draw_sidebar(
        self,
        surface: pygame.Surface,
        state: VisualizationState,
        mouse_pos: tuple[int, int],
    ) -> None:
        self._draw_card(surface, self.sidebar_rect)

        assert self._subtitle_font is not None
        assert self._section_font is not None
        assert self._legend_font is not None
        assert self._state_badge_font is not None

        pad_x = self.sidebar_rect.left + 18
        inner_w = self.sidebar_rect.width - 36

        is_active = state.nav_state in ('NAVIGATING', 'WAITING_FOR_START')
        self._draw_action_button(
            surface=surface,
            rect=self.nav_button_rect,
            text='Parar Navegação' if is_active else 'Iniciar Navegação',
            keycap='Espaço',
            style='danger' if is_active else 'primary',
            mouse_pos=mouse_pos,
        )
        self._draw_action_button(
            surface=surface,
            rect=self.generate_button_rect,
            text='Novo Labirinto',
            keycap='R',
            style='secondary',
            mouse_pos=mouse_pos,
        )

        badge_bg, badge_fg = STATE_BADGE_COLORS.get(
            state.nav_state, ((226, 232, 240), COLOR_TEXT_PRIMARY)
        )
        pygame.draw.rect(surface, badge_bg, self.state_badge_rect, border_radius=8)
        badge_text = self._state_badge_font.render(
            f'ESTADO: {state.nav_state}', True, badge_fg
        )
        surface.blit(
            badge_text, badge_text.get_rect(center=self.state_badge_rect.center)
        )

        metrics_y = self.state_badge_rect.bottom + 16
        section_surf = self._section_font.render(
            'MÉTRICAS A* / NAVEGAÇÃO', True, COLOR_TEXT_SECONDARY
        )
        surface.blit(section_surf, (pad_x, metrics_y))

        steps_val = str(state.path_steps) if state.path else '—'
        nodes_val = str(state.expanded_nodes) if state.expanded_nodes else '—'
        time_val = f'{state.execution_time_ms:.2f} ms' if state.execution_time_ms else '—'
        replan_val = f'{state.replan_count} / {len(state.dynamic_obstacles)}'

        card_w = (inner_w - 10) // 2
        card_h = 54
        row1_y = metrics_y + 18
        self._draw_metric_tile(
            surface, pygame.Rect(pad_x, row1_y, card_w, card_h), 'Passos', steps_val
        )
        self._draw_metric_tile(
            surface,
            pygame.Rect(pad_x + card_w + 10, row1_y, card_w, card_h),
            'Expandidos',
            nodes_val,
        )
        row2_y = row1_y + card_h + 8
        self._draw_metric_tile(
            surface, pygame.Rect(pad_x, row2_y, card_w, card_h), 'Tempo A*', time_val
        )
        self._draw_metric_tile(
            surface,
            pygame.Rect(pad_x + card_w + 10, row2_y, card_w, card_h),
            'Replan / Obs',
            replan_val,
        )

        legend_title_y = row2_y + card_h + 18
        legend_title = self._section_font.render('LEGENDA', True, COLOR_TEXT_SECONDARY)
        surface.blit(legend_title, (pad_x, legend_title_y))

        legend_items = [
            (COLOR_START, f'Início {state.start}'),
            (COLOR_GOAL, f'Objetivo {state.goal}'),
            (COLOR_ROBOT, 'Thymio II + Orientação'),
            (COLOR_OBSTACLE, 'Obstáculo Físico Detetado'),
            (COLOR_VISITED, 'Célula Percorrida'),
            (COLOR_PATH, 'Trajetória Planeada (A*)'),
            (COLOR_EXPLORED, 'Nós Explorados'),
            (COLOR_WALL, 'Parede do Mapa'),
        ]
        item_y = legend_title_y + 20
        swatch_size = 13
        footer_limit_y = self.sidebar_rect.bottom - 34

        for color, label in legend_items:
            if item_y + 20 > footer_limit_y:
                break
            swatch_rect = pygame.Rect(pad_x, item_y + 2, swatch_size, swatch_size)
            pygame.draw.rect(surface, color, swatch_rect, border_radius=4)
            pygame.draw.rect(surface, COLOR_GRID_BORDER, swatch_rect, 1, border_radius=4)
            text_surf = self._legend_font.render(label, True, COLOR_TEXT_PRIMARY)
            surface.blit(text_surf, (swatch_rect.right + 10, item_y - 1))
            item_y += 23

        pos_info = (
            f'Pos: ({state.robot_x:.2f}, {state.robot_y:.2f}) m'
            if state.have_odom
            else 'Câmara: a aguardar ID 10'
        )
        footer_text = self._subtitle_font.render(
            f'{pos_info}  •  ESC sair', True, COLOR_TEXT_SECONDARY
        )
        surface.blit(footer_text, (pad_x, self.sidebar_rect.bottom - 24))

    def _draw_action_button(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        text: str,
        keycap: str,
        style: str,
        mouse_pos: tuple[int, int],
    ) -> None:
        assert self._button_font is not None
        assert self._keycap_font is not None

        hovered = rect.collidepoint(mouse_pos)
        if style == 'primary':
            bg = COLOR_BUTTON_PRIMARY_HOVER if hovered else COLOR_BUTTON_PRIMARY
            fg = COLOR_TEXT_WHITE
            key_bg = COLOR_BUTTON_PRIMARY_KEY
            key_fg = COLOR_TEXT_WHITE
            pygame.draw.rect(surface, bg, rect, border_radius=12)
        elif style == 'danger':
            bg = COLOR_BUTTON_DANGER_HOVER if hovered else COLOR_BUTTON_DANGER
            fg = COLOR_TEXT_WHITE
            key_bg = COLOR_BUTTON_DANGER_KEY
            key_fg = COLOR_TEXT_WHITE
            pygame.draw.rect(surface, bg, rect, border_radius=12)
        else:
            bg = COLOR_BUTTON_SECONDARY_HOVER if hovered else COLOR_BUTTON_SECONDARY
            fg = COLOR_TEXT_PRIMARY
            key_bg = COLOR_BUTTON_SECONDARY_KEY
            key_fg = COLOR_TEXT_PRIMARY
            pygame.draw.rect(surface, bg, rect, border_radius=12)
            pygame.draw.rect(
                surface, COLOR_BUTTON_SECONDARY_BORDER, rect, 1, border_radius=12
            )

        label_surf = self._button_font.render(text, True, fg)
        surface.blit(
            label_surf, (rect.left + 14, rect.centery - label_surf.get_height() // 2)
        )

        key_surf = self._keycap_font.render(keycap, True, key_fg)
        key_w = max(24, key_surf.get_width() + 12)
        key_h = 20
        key_rect = pygame.Rect(
            rect.right - key_w - 10, rect.centery - key_h // 2, key_w, key_h
        )
        pygame.draw.rect(surface, key_bg, key_rect, border_radius=6)
        surface.blit(key_surf, key_surf.get_rect(center=key_rect.center))

    def _draw_metric_tile(
        self, surface: pygame.Surface, rect: pygame.Rect, label: str, value: str
    ) -> None:
        assert self._metric_label_font is not None
        assert self._metric_value_font is not None

        pygame.draw.rect(surface, COLOR_METRIC_BG, rect, border_radius=10)
        pygame.draw.rect(surface, COLOR_GRID_LINE, rect, 1, border_radius=10)

        label_surf = self._metric_label_font.render(label, True, COLOR_TEXT_SECONDARY)
        value_surf = self._metric_value_font.render(value, True, COLOR_TEXT_PRIMARY)

        surface.blit(label_surf, (rect.left + 10, rect.top + 6))
        surface.blit(value_surf, (rect.left + 10, rect.top + 23))
