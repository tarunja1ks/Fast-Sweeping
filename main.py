import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from regions import regions
from pathplanner import pathplanner

def read_input(filename, robot_positions):

    filereader = open(filename, "r")

    # reading the number of robots
    num_robots = int(filereader.readline())

    # reading the robot positions
    for i in range(num_robots):
        robot_positions.append(np.array([int(j) for j in filereader.readline().split()]))

    grid = []
    grid_file_input = filereader.readlines()
    for i in range(0, len(grid_file_input)): # iterating row by row in the file
        grid_row=[]
        for j in grid_file_input[i].strip(): # adding each element in the column of the file
            grid_row.append(int(j))
        grid_row = np.array(grid_row)
        grid.append(grid_row)
    grid=np.array(grid, dtype=float) # converting to float since fast sweeping uses np.inf(only works in float arrays)
    filereader.close()
    return grid

robot_positions=[]
grid = read_input("maps/normal.txt", robot_positions) # reading input for grid and also filling up the robot positions numpy array
robot_positions = np.array(robot_positions) # convering from list into numpy array

    