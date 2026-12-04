import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from regions import regions
from pathplanner import pathplanner

COLORS = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']


def check_inputs(grid_rows, robot_positions):
    """Make sure the map and robot positions are valid. Raises ValueError if not."""
    if len(grid_rows) == 0:
        raise ValueError("Map is empty")

    # map must be rectangular and only hold 0s and 1s
    width = len(grid_rows[0])
    for r, row in enumerate(grid_rows):
        if len(row) != width:
            raise ValueError(f"Map is not rectangular: row {r} has {len(row)} cells, expected {width}")
        for c, ch in enumerate(row):
            if ch != '0' and ch != '1':
                raise ValueError(f"Invalid map value '{ch}' at row {r}, col {c} (must be 0 or 1)")

    if len(robot_positions) == 0:
        raise ValueError("No robots given")

    # every robot must be on the map, on open floor, and on its own cell
    height = len(grid_rows)
    seen = []
    for k, pos in enumerate(robot_positions):
        r, c = int(pos[0]), int(pos[1])
        if r < 0 or r >= height or c < 0 or c >= width:
            raise ValueError(f"Robot {k} at ({r}, {c}) is outside the map")
        elif grid_rows[r][c] == '0':
            raise ValueError(f"Robot {k} at ({r}, {c}) is inside a wall")
        elif (r, c) in seen:
            raise ValueError(f"Robot {k} at ({r}, {c}) is on the same cell as another robot")
        seen.append((r, c))


def read_input(filename, robot_positions):

    filereader = open(filename, "r")

    # reading the number of robots
    num_robots = int(filereader.readline())

    # reading the robot positions
    for i in range(num_robots):
        robot_positions.append(np.array([int(j) for j in filereader.readline().split()]))

    # reading the map rows as text first (skipping blank lines) so they can be checked
    grid_file_input = [line.strip() for line in filereader.readlines() if line.strip() != ""]
    filereader.close()

    # checking the map and robots before converting anything to numbers
    check_inputs(grid_file_input, robot_positions)

    grid = []
    for i in range(0, len(grid_file_input)): # iterating row by row in the file
        grid_row=[]
        for j in grid_file_input[i]: # adding each element in the column of the file
            grid_row.append(int(j))
        grid_row = np.array(grid_row)
        grid.append(grid_row)
    grid=np.array(grid, dtype=float) # converting to float since fast sweeping uses np.inf(only works in float arrays)
    return grid


def all_cells_cleaned(labels, paths):
    """Return True if every cell that belongs to some robot is on that robot's path."""
    for k, path in enumerate(paths):
        visited = np.zeros(labels.shape, dtype=bool)
        for cell in path:
            visited[cell] = True
        if np.any((labels == k) & ~visited):
            return False
    return True


def display_results(grid, labels, paths, gif_name="cleaning.gif"):
    """Print stats, save them to results.txt, and save an animated GIF of the robots cleaning."""
    # stats for each robot
    lines = []
    for k, path in enumerate(paths):
        area = int(np.sum(labels == k))
        repeats = len(path) - area
        lines.append(f"Robot {k}: area {area} cells, path length {len(path)}, repeated steps {repeats}")
    lines.append(f"Floor fully cleaned after {max(len(p) for p in paths)} steps (slowest robot)")

    for line in lines:
        print(line)
    with open("results.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    # animation: draw each robot's path growing over time
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(grid, cmap="gray", vmin=0, vmax=1)       # walls black, floor white
    ax.axis("off")

    trails = []
    dots = []
    for k in range(len(paths)):
        trail, = ax.plot([], [], color=COLORS[k % len(COLORS)], linewidth=1.5)
        dot, = ax.plot([], [], "o", color=COLORS[k % len(COLORS)], markersize=8, markeredgecolor="black")
        trails.append(trail)
        dots.append(dot)

    longest = max(len(p) for p in paths)
    num_frames = 60

    def draw_frame(frame):
        step = int(longest * (frame + 1) / num_frames)
        for k, path in enumerate(paths):
            done = path[:step + 1]
            rows = [cell[0] for cell in done]
            cols = [cell[1] for cell in done]
            trails[k].set_data(cols, rows)              # matplotlib wants (x, y) = (col, row)
            dots[k].set_data([cols[-1]], [rows[-1]])
        ax.set_title(f"Cleaning: step {step} of {longest}")
        return trails + dots

    animation = FuncAnimation(fig, draw_frame, frames=num_frames)
    animation.save(gif_name, writer=PillowWriter(fps=10))
    fig.savefig("cleaning_paths.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {gif_name}, cleaning_paths.png and results.txt")


def main():
    # 1. read and check the input file
    if len(sys.argv) > 1:
        filename = sys.argv[1]
    else:
        filename = "maps/normal.txt"

    robot_positions = []
    try:
        grid = read_input(filename, robot_positions) # reading input for grid and also filling up the robot positions list
    except (ValueError, FileNotFoundError) as error:
        print("Error:", error)
        sys.exit(1)
    robot_positions = np.array(robot_positions) # converting from list into numpy array

    region_solver = regions()
    planner = pathplanner()

    # 2. balance the regions: repeat until no robot moves
    moved = True
    rounds = 0
    while moved and rounds < 50:
        labels = region_solver.assign_regions(robot_positions, grid)
        robot_positions, moved = region_solver.move_robots(labels, robot_positions)
        rounds += 1
    print(f"Regions balanced after {rounds} rounds")

    # 3. plan a cleaning path for each robot from its balanced spot
    paths = []
    for k in range(len(robot_positions)):
        path, repeats = planner.plan_path(grid, labels, k, robot_positions[k])
        paths.append(path)

    # 4. make sure nothing was missed
    if not all_cells_cleaned(labels, paths):
        print("Error: some cells were not cleaned")
        sys.exit(1)
    print("Check passed: every reachable cell was cleaned")

    # 5. show and save the results
    display_results(grid, labels, paths)


if __name__ == "__main__":
    main()
