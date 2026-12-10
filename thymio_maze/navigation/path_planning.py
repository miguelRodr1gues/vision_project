"""Implementação do algoritmo A* com heurística de Manhattan para grelhas 2D.

Preserva integralmente a implementação original de path_planning.py com suporte
a obstáculos dinâmicos (blocked_cells) para replaneamento em tempo real.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time

from thymio_maze.navigation.mapping import (
    DEFAULT_GOAL,
    DEFAULT_START,
    FREE,
    MazeGrid,
    Position,
)

ORTHOGONAL_MOVES: tuple[Position, ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class PathfindingResult:
    """Resultado da pesquisa A* entre a posição inicial e o objetivo."""

    path: list[Position]
    explored_nodes: list[Position]
    expanded_nodes: int
    execution_time_ms: float

    @property
    def found(self) -> bool:
        return len(self.path) > 0


def manhattan_distance(a: Position, b: Position) -> int:
    """Calcula a distância de Manhattan entre duas células da grelha."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_path(
    came_from: dict[Position, Position],
    current: Position,
) -> list[Position]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(
    grid: MazeGrid,
    start: Position = DEFAULT_START,
    goal: Position = DEFAULT_GOAL,
    blocked_cells: set[Position] | None = None,
) -> PathfindingResult:
    """Encontra o caminho ótimo (custos uniformes) entre start e goal usando A*."""
    start_time = time.perf_counter()
    blocked = blocked_cells or set()

    if not grid or not grid[0]:
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return PathfindingResult([], [], 0, elapsed_ms)

    rows, cols = len(grid), len(grid[0])
    if not (0 <= start[0] < rows and 0 <= start[1] < cols):
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return PathfindingResult([], [], 0, elapsed_ms)
    if not (0 <= goal[0] < rows and 0 <= goal[1] < cols):
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return PathfindingResult([], [], 0, elapsed_ms)
    if (
        grid[start[0]][start[1]] != FREE
        or grid[goal[0]][goal[1]] != FREE
        or start in blocked
        or goal in blocked
    ):
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return PathfindingResult([], [], 0, elapsed_ms)

    # Fila de prioridade: (f_score, h_score, ordem_insercao, posicao)
    open_heap: list[tuple[int, int, int, Position]] = []
    counter = 0
    initial_h = manhattan_distance(start, goal)
    heapq.heappush(open_heap, (initial_h, initial_h, counter, start))

    g_score: dict[Position, int] = {start: 0}
    came_from: dict[Position, Position] = {}
    closed_set: set[Position] = set()
    explored_order: list[Position] = []

    while open_heap:
        _, _, _, current = heapq.heappop(open_heap)
        if current in closed_set:
            continue

        closed_set.add(current)
        explored_order.append(current)

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return PathfindingResult(
                path=_reconstruct_path(came_from, current),
                explored_nodes=explored_order,
                expanded_nodes=len(explored_order),
                execution_time_ms=elapsed_ms,
            )

        current_g = g_score[current]
        row, col = current

        for d_row, d_col in ORTHOGONAL_MOVES:
            neighbor = (row + d_row, col + d_col)
            n_row, n_col = neighbor

            if not (0 <= n_row < rows and 0 <= n_col < cols):
                continue
            if (
                grid[n_row][n_col] != FREE
                or neighbor in blocked
                or neighbor in closed_set
            ):
                continue

            tentative_g = current_g + 1
            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                h_val = manhattan_distance(neighbor, goal)
                f_val = tentative_g + h_val
                counter += 1
                heapq.heappush(open_heap, (f_val, h_val, counter, neighbor))

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return PathfindingResult(
        path=[],
        explored_nodes=explored_order,
        expanded_nodes=len(explored_order),
        execution_time_ms=elapsed_ms,
    )
