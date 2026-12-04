# Plans a cleaning path for each robot that covers every cell in its region.
import numpy as np
from regions import regions

# the 4 directions a robot can step: up, down, left, right
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class pathplanner:
    def __init__(self):
        self.solver = regions()   # reuse fast sweeping from regions.py

    def neighbors(self, cell, shape):
        """Return the in-bounds up/down/left/right neighbors of a cell."""
        result = []
        for dr, dc in MOVES:
            r, c = cell[0] + dr, cell[1] + dc
            if 0 <= r < shape[0] and 0 <= c < shape[1]:
                result.append((r, c))
        return result

    def descend(self, times, target):
        """Walk downhill on a travel-time map from target back to its source (time 0).

        Returns the cells from the source to the target, in driving order.
        """
        route = [target]
        cell = target
        while times[cell] > 0:
            # step to the neighbor with the smallest travel time
            best = min(self.neighbors(cell, times.shape), key=lambda n: times[n])
            if times[best] >= times[cell]:
                raise RuntimeError(f"descend got stuck at {cell}")
            cell = best
            route.append(cell)
        route.reverse()
        return route

    def plan_path(self, grid, labels, robot_index, start):
        """Plan a path for one robot that cleans every reachable cell in its region.

        grid        : speed grid (1 = floor, 0 = wall)
        labels      : which robot owns each cell (from assign_regions)
        robot_index : which robot this is
        start       : robot's starting cell (its region center)
        Returns (path, repeats): the list of cells visited in order, and how many
        steps went over cells that were already clean.
        """
        start = tuple(int(v) for v in start)

        # treat every cell outside this robot's region as a wall
        region_grid = np.where(labels == robot_index, grid, 0)

        # how far each region cell is from the start
        home_times = self.solver.fast_sweeping_eikonal(region_grid, start)

        # cells this robot must clean (in its region and reachable from the start)
        to_clean = (labels == robot_index) & np.isfinite(home_times)
        cleaned = np.zeros(grid.shape, dtype=bool)

        cell = start
        cleaned[cell] = True
        path = [cell]

        while (to_clean & ~cleaned).any():
            # uncleaned neighbors this robot is allowed to step onto
            options = []
            for n in self.neighbors(cell, grid.shape):
                if to_clean[n] and not cleaned[n]:
                    options.append(n)

            if options:
                # go to the one farthest from home: clean the edges first,
                # so the uncleaned area stays in one piece around the start
                cell = max(options, key=lambda n: home_times[n])
                cleaned[cell] = True
                path.append(cell)
            else:
                # dead end: find the nearest uncleaned cell and drive there
                here_times = self.solver.fast_sweeping_eikonal(region_grid, cell)
                remaining = np.where(to_clean & ~cleaned, here_times, np.inf)
                target = np.unravel_index(np.argmin(remaining), remaining.shape)
                target = (int(target[0]), int(target[1]))

                route = self.descend(here_times, target)
                for step in route[1:]:          # route[0] is where we already are
                    cleaned[step] = True
                    path.append(step)
                cell = target

        repeats = len(path) - int(to_clean.sum())
        return path, repeats
