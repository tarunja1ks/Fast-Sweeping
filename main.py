# main file: reads and checks the map, splits the floor between robots, plans their paths and saves a gif
import sys
import numpy as np
from PIL import Image
from regions import regions
from pathplanner import pathplanner

COLORS = [(214, 39, 40), (31, 119, 180), (44, 160, 44), (255, 127, 14), (148, 103, 189), (23, 190, 207)]
# rgb colors for red, blue, green, orange, purple, cyan

def check_inputs(grid_file_input, robot_positions):
    num_rows = len(grid_file_input)
    num_cols = len(grid_file_input[0])
    for row in range(num_rows):
        if len(grid_file_input[row]) != num_cols: # checking if its a rectangle by seeing if the columns have different lengths
            sys.exit(f"Error: the map is not rectangular, row {row} has a different length than row 0")
        for col in range(num_cols):
            if grid_file_input[row][col] != "0" and grid_file_input[row][col] != "1": # checking if its not 1 or 0 and is some random character/number 
                sys.exit(f"Error: map value at row {row}, column {col} is not a 0 or 1")

    for i in range(len(robot_positions)):
        row, col = robot_positions[i]
        if row < 0 or row >= num_rows or col < 0 or col >= num_cols: # checking if robot is out of bounds in the map by comparing to number of rows/columns
            sys.exit(f"Error: robot {i} at ({row}, {col}) is outside the map")
        if grid_file_input[row][col] == "0": # checking if the robot is inside of a wall, which wouldnt work
            sys.exit(f"Error: robot {i} at ({row}, {col}) is inside a wall")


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


def make_gif(grid, labels, paths, gif_name):
    # one square per cell: walls black, dirty cells a light version of the robot's color, cleaned cells full color
    image = np.zeros((grid.shape[0], grid.shape[1], 3), dtype=np.uint8)
    for i in range(len(paths)):
        image[labels == i] = np.array(COLORS[i % len(COLORS)]) // 3 + 170

    frames = []
    for step in range(max(len(path) for path in paths)):
        for i in range(len(paths)):
            if step < len(paths[i]):
                image[paths[i][step]] = COLORS[i % len(COLORS)]
        frame = image.copy()
        for i in range(len(paths)):
            frame[paths[i][min(step, len(paths[i]) - 1)]] = (255, 255, 255) # robots are white squares
        frames.append(Image.fromarray(frame).resize((grid.shape[1] * 15, grid.shape[0] * 15), Image.NEAREST))
    frames[0].save(gif_name, save_all=True, append_images=frames[1:], duration=50, loop=0)


def main():
    filename = input("Enter the map file name: ")
    robot_positions = []
    try:
        grid = read_input(filename, robot_positions)
    except Exception: # general check: anything wrong with the file that the specific checks don't cover
        sys.exit("Error: could not read the file, check that it exists and follows the map format")

    # assign cells and move robots to the middle of their regions until nobody moves
    # (capped at 25 rounds in case two robots keep swapping back and forth)
    region_maker = regions()
    centers = np.array(robot_positions)
    moved = True
    rounds = 0
    while moved and rounds < 25:
        labels = region_maker.assign_regions(centers, grid)
        centers, moved = region_maker.move_robots(labels, centers)
        rounds += 1
    labels = region_maker.assign_regions(centers, grid)

    if np.any((grid == 1) & (labels == -1)):
        sys.exit("Error: some open cells can't be reached by any robot, so not every cell can be cleaned")

    planner = pathplanner()
    paths = []
    cleaned = np.zeros(grid.shape, dtype=bool)
    for i in range(len(robot_positions)): # plan a path for each robot
        paths.append(planner.plan_coverage(grid, labels, i, robot_positions[i]))
        for cell in paths[i]:
            cleaned[cell] = True

    if np.any((grid == 1) & ~cleaned):
        sys.exit("Error: not every open cell was cleaned")

    for i in range(len(paths)):
        print(f"robot {i}: path length {len(paths[i]) - 1}, region has {np.sum(labels == i)} cells")
    print(f"time to clean the whole floor: {max(len(path) - 1 for path in paths)} steps")

    gif_name = filename.replace(".txt", ".gif")
    make_gif(grid, labels, paths, gif_name)
    print(f"saved the animation to {gif_name}")


main()