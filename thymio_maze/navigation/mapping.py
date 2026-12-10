"""Maze representation, DFS generator, file loader, and thread-safe MazeMap manager (ROS-free).

Preserves the Recursive Backtracking (DFS) maze generator, BFS connectivity
check, file loader, and grid <-> world coordinate conversions from the original
ROS 2 mapping module.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random
import threading

FREE = 0
WALL = 1
DYNAMIC_OBSTACLE = 2

DEFAULT_SIZE = 6
DEFAULT_START = (0, 0)
DEFAULT_GOAL = (5, 5)
DEFAULT_EXTRA_PATHS_RATIO = 0.15

Position = tuple[int, int]
MazeGrid = list[list[int]]


class MazeGenerator:
    """Gera labirintos aleatórios em grelha usando Recursive Backtracking (DFS)."""

    def __init__(
        self,
        rows: int = DEFAULT_SIZE,
        cols: int = DEFAULT_SIZE,
        start: Position = DEFAULT_START,
        goal: Position = DEFAULT_GOAL,
        extra_paths_ratio: float = DEFAULT_EXTRA_PATHS_RATIO,
        seed: int | None = None,
    ) -> None:
        if rows < 3 or cols < 3:
            raise ValueError('As dimensões do labirinto devem ser pelo menos 3x3.')
        if not (0 <= start[0] < rows and 0 <= start[1] < cols):
            raise ValueError(f'Posição inicial fora dos limites: {start}')
        if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
            raise ValueError(f'Posição objetivo fora dos limites: {goal}')
        if not (0.0 <= extra_paths_ratio <= 1.0):
            raise ValueError('extra_paths_ratio deve estar entre 0.0 e 1.0.')

        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.extra_paths_ratio = extra_paths_ratio
        self._rng = random.Random(seed)
        self.last_removed_walls = 0

    def generate(self) -> MazeGrid:
        """Gera e devolve uma matriz rows x cols (0 = livre, 1 = parede)."""
        grid: MazeGrid = [[WALL for _ in range(self.cols)] for _ in range(self.rows)]

        start_row, start_col = self.start
        grid[start_row][start_col] = FREE
        self._carve_passages(grid, self.start)
        self._connect_goal(grid)
        self.last_removed_walls = self._remove_extra_walls(grid)

        return grid

    def _carve_passages(self, grid: MazeGrid, current: Position) -> None:
        """Escava caminhos recursivamente (DFS) avançando duas células por passo."""
        row, col = current
        directions = [(-2, 0), (2, 0), (0, -2), (0, 2)]
        self._rng.shuffle(directions)

        for d_row, d_col in directions:
            next_row = row + d_row
            next_col = col + d_col

            if (
                0 <= next_row < self.rows
                and 0 <= next_col < self.cols
                and grid[next_row][next_col] == WALL
            ):
                grid[row + d_row // 2][col + d_col // 2] = FREE
                grid[next_row][next_col] = FREE
                self._carve_passages(grid, (next_row, next_col))

    def _connect_goal(self, grid: MazeGrid) -> None:
        """Garante que o objetivo está livre e ligado à rede principal do labirinto."""
        goal_row, goal_col = self.goal
        if grid[goal_row][goal_col] == FREE:
            return

        grid[goal_row][goal_col] = FREE
        if self._has_free_orthogonal_neighbor(grid, goal_row, goal_col):
            return

        connectors: list[Position] = []
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n_row, n_col = goal_row + d_row, goal_col + d_col
            if (
                0 <= n_row < self.rows
                and 0 <= n_col < self.cols
                and grid[n_row][n_col] == WALL
                and self._has_free_orthogonal_neighbor(
                    grid, n_row, n_col, exclude=self.goal
                )
            ):
                connectors.append((n_row, n_col))

        if connectors:
            conn_row, conn_col = self._rng.choice(connectors)
            grid[conn_row][conn_col] = FREE

    def _has_free_orthogonal_neighbor(
        self,
        grid: MazeGrid,
        row: int,
        col: int,
        exclude: Position | None = None,
    ) -> bool:
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n_row, n_col = row + d_row, col + d_col
            if exclude is not None and (n_row, n_col) == exclude:
                continue
            if (
                0 <= n_row < self.rows
                and 0 <= n_col < self.cols
                and grid[n_row][n_col] == FREE
            ):
                return True
        return False

    def _remove_extra_walls(self, grid: MazeGrid) -> int:
        """Remove paredes adicionais para criar caminhos alternativos sem abrir salas 2x2."""
        if self.extra_paths_ratio <= 0.0:
            return 0

        candidates = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self._is_removable_wall(grid, r, c)
        ]

        if not candidates:
            return 0

        self._rng.shuffle(candidates)
        target_removals = max(1, round(len(candidates) * self.extra_paths_ratio))
        removed = 0

        for row, col in candidates:
            if removed >= target_removals:
                break
            if self._is_removable_wall(grid, row, col):
                grid[row][col] = FREE
                removed += 1

        return removed

    def _is_removable_wall(self, grid: MazeGrid, row: int, col: int) -> bool:
        """Verifica se remover a parede liga dois corredores mantendo a estrutura."""
        if grid[row][col] != WALL:
            return False

        up = self._cell_value(grid, row - 1, col)
        down = self._cell_value(grid, row + 1, col)
        left = self._cell_value(grid, row, col - 1)
        right = self._cell_value(grid, row, col + 1)

        separates_vertical = up == FREE and down == FREE and left == WALL and right == WALL
        separates_horizontal = left == FREE and right == FREE and up == WALL and down == WALL

        if not (separates_vertical or separates_horizontal):
            return False

        return not self._creates_open_2x2(grid, row, col)

    def _cell_value(self, grid: MazeGrid, row: int, col: int) -> int:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return grid[row][col]
        return WALL

    def _creates_open_2x2(self, grid: MazeGrid, row: int, col: int) -> bool:
        for top in (row - 1, row):
            for left in (col - 1, col):
                if top < 0 or left < 0 or top + 1 >= self.rows or left + 1 >= self.cols:
                    continue
                block = (
                    (top, left),
                    (top, left + 1),
                    (top + 1, left),
                    (top + 1, left + 1),
                )
                if all(
                    (r, c) == (row, col) or grid[r][c] == FREE
                    for r, c in block
                ):
                    return True
        return False


def has_path(
    grid: MazeGrid,
    start: Position = DEFAULT_START,
    goal: Position = DEFAULT_GOAL,
) -> bool:
    """Verifica por BFS se existe caminho livre (células == FREE) entre start e goal."""
    if not grid or not grid[0]:
        return False

    rows, cols = len(grid), len(grid[0])
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        return False
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        return False
    if grid[start[0]][start[1]] != FREE or grid[goal[0]][goal[1]] != FREE:
        return False

    queue: deque[Position] = deque([start])
    visited: set[Position] = {start}

    while queue:
        row, col = queue.popleft()
        if (row, col) == goal:
            return True

        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n_row, n_col = row + d_row, col + d_col
            if (
                0 <= n_row < rows
                and 0 <= n_col < cols
                and (n_row, n_col) not in visited
                and grid[n_row][n_col] == FREE
            ):
                visited.add((n_row, n_col))
                queue.append((n_row, n_col))

    return False


def has_open_2x2_block(grid: MazeGrid) -> bool:
    """Deteta se existem áreas abertas 2x2."""
    rows, cols = len(grid), len(grid[0])
    for r in range(rows - 1):
        for c in range(cols - 1):
            if (
                grid[r][c] == FREE
                and grid[r][c + 1] == FREE
                and grid[r + 1][c] == FREE
                and grid[r + 1][c + 1] == FREE
            ):
                return True
    return False


def load_maze_from_file(file_path: str | Path) -> MazeGrid:
    """Carrega uma grelha 0/1 a partir de um ficheiro de texto (ignora comentários #)."""
    grid: MazeGrid = []
    with open(file_path, 'r', encoding='utf-8') as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue
            row = [int(token) for token in line.split()]
            if any(v not in (FREE, WALL) for v in row):
                raise ValueError(f'Valores inválidos no ficheiro de mapa: {row}')
            grid.append(row)

    if not grid or any(len(row) != len(grid[0]) for row in grid):
        raise ValueError(f'Matriz inválida em {file_path}')
    return grid


# ---------------------------------------------------------------------------
# Conversões de coordenadas: grelha (row, col) <-> mundo (x, y) em metros
# Convenção right-handed:
#   - Origem do mundo (0.0, 0.0) = centro da célula inicial (start_row, start_col)
#   - +X aponta para a direita (col crescente, theta = 0)
#   - +Y aponta para cima (row decrescente, theta = +pi/2)
# ---------------------------------------------------------------------------

def grid_to_world(
    row: int,
    col: int,
    cell_size_m: float,
    start: Position = DEFAULT_START,
) -> tuple[float, float]:
    """Converte centro de célula (row, col) para coordenadas (x, y) em metros."""
    x = (col - start[1]) * cell_size_m
    y = (start[0] - row) * cell_size_m
    return x, y


def world_to_grid(
    x: float,
    y: float,
    cell_size_m: float,
    start: Position = DEFAULT_START,
) -> Position:
    """Converte coordenadas (x, y) em metros para a célula (row, col) mais próxima."""
    col = start[1] + int(round(x / cell_size_m))
    row = start[0] - int(round(y / cell_size_m))
    return row, col


class MazeMap:
    """Thread-safe container for the active maze grid, start/goal, and dynamic obstacles."""

    def __init__(
        self,
        map_source: str = 'generate',
        map_file: str = '',
        rows: int = DEFAULT_SIZE,
        cols: int = DEFAULT_SIZE,
        extra_paths_ratio: float = DEFAULT_EXTRA_PATHS_RATIO,
        seed: int | None = None,
        cell_size_m: float = 0.25,
        start: Position = DEFAULT_START,
        goal: Position = DEFAULT_GOAL,
    ) -> None:
        self.map_source = str(map_source)
        self.map_file = str(map_file)
        self.rows = int(rows)
        self.cols = int(cols)
        self.extra_paths_ratio = float(extra_paths_ratio)
        self.seed = None if (seed is None or seed < 0) else int(seed)
        self.cell_size_m = float(cell_size_m)
        self.start: Position = (int(start[0]), int(start[1]))
        self.goal: Position = (int(goal[0]), int(goal[1]))

        self.generator = MazeGenerator(
            rows=self.rows,
            cols=self.cols,
            start=self.start,
            goal=self.goal,
            extra_paths_ratio=self.extra_paths_ratio,
            seed=self.seed,
        )

        self._lock = threading.Lock()
        self.base_grid: MazeGrid = []
        self.dynamic_obstacles: set[Position] = set()
        self._load_or_generate_unlocked()

    def _load_or_generate_unlocked(self) -> None:
        if self.map_source == 'file' and self.map_file and Path(self.map_file).is_file():
            grid = load_maze_from_file(self.map_file)
            self.rows = len(grid)
            self.cols = len(grid[0])
            self.start = (
                min(self.start[0], self.rows - 1),
                min(self.start[1], self.cols - 1),
            )
            self.goal = (
                min(self.goal[0], self.rows - 1),
                min(self.goal[1], self.cols - 1),
            )
            self.base_grid = grid
        else:
            self.base_grid = self.generator.generate()

        if not has_path(self.base_grid, self.start, self.goal):
            raise RuntimeError(
                'Mapa carregado/gerado não tem caminho válido entre início e objetivo.'
            )

    def regenerate(self) -> MazeGrid:
        """Regenerate (or reload) the maze and clear all dynamic obstacles."""
        with self._lock:
            self.dynamic_obstacles.clear()
            self._load_or_generate_unlocked()
            return [row[:] for row in self.base_grid]

    def add_dynamic_obstacle(self, cell: Position) -> bool:
        """Add a dynamic obstacle if it lies on a free cell (excluding start and goal)."""
        r, c = cell
        with self._lock:
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                return False
            if self.base_grid[r][c] != FREE or cell in (self.start, self.goal):
                return False
            if cell in self.dynamic_obstacles:
                return False
            self.dynamic_obstacles.add(cell)
            return True

    def clear_dynamic_obstacles(self) -> None:
        with self._lock:
            self.dynamic_obstacles.clear()

    def get_dynamic_obstacles(self) -> set[Position]:
        with self._lock:
            return set(self.dynamic_obstacles)

    def get_grid_copy(self) -> MazeGrid:
        with self._lock:
            return [row[:] for row in self.base_grid]
