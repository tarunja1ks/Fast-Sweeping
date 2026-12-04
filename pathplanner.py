# this file plans the path each robot drives to clean every cell in its region
import numpy as np
from regions import regions


class pathplanner:
    def neighbors(self, grid, cell):
        # the up, down, left and right cells that are inside the map
        row, col = cell
        result = []
        for r, c in [(row, col - 1), (row, col + 1), (row - 1, col), (row + 1, col)]:
            if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                result.append((r, c))
        return result

    def gradient_descent(self, travel_time, goal):
        # travel time is 0 at the robot and grows outward, so stepping downhill from the goal leads back to the robot
        path = [goal]
        while travel_time[path[-1]] > 0:
            path.append(min(self.neighbors(travel_time, path[-1]), key=lambda cell: travel_time[cell]))
        return path[::-1] # flip it so it goes robot -> goal

    def plan_coverage(self, grid, labels, robot_index, start):
        dirty = (labels == robot_index) # cells this robot still has to clean
        current = (int(start[0]), int(start[1]))
        dirty[current] = False
        path = [current]

        while dirty.any(): # keep replanning until the whole region is clean
            dirty_neighbors = [cell for cell in self.neighbors(grid, current) if dirty[cell]]
            if len(dirty_neighbors) > 0:
                route = [dirty_neighbors[0]]
            else:
                # nothing dirty next to the robot, so drive to the closest dirty cell
                travel_time = regions().fast_sweeping_eikonal(grid, current)
                dirty_cells = [tuple(cell) for cell in np.argwhere(dirty)]
                goal = min(dirty_cells, key=lambda cell: travel_time[cell])
                route = self.gradient_descent(travel_time, goal)[1:]

            for cell in route:
                dirty[cell] = False # the robot cleans every cell it drives over
                path.append(cell)
            current = path[-1]
        return path