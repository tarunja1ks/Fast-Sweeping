# this file is to do assigning cleaning regions to each robot
import numpy as np
class regions:
    def update_cell(self, vertical_cells_value, horizontal_cells_value, speed = 1.0): # speed is 1 or 0 and its always 1 since the obstacles get filtered out from the sweep
        min_vert_cell = min(vertical_cells_value) # best vertical neighbhor
        min_hor_cell = min(horizontal_cells_value) # best horizontal negihbhor
        if min_vert_cell == np.inf and min_hor_cell == np.inf:
            return np.inf # if all surrounding cells not viisted then no way to visit this cell

        time_one_cell = 1/ speed # this is the time it takes to cross one cell my eikonal equation ||grad(T)|| = 1/s
        t= np.inf # travel time initialization for the current cell
        if(abs(min_vert_cell-min_hor_cell) >= time_one_cell): # seeing if theres a difference between both cells biggerr than the travel time across one cell 
            # one sided so we come in from the horizontal or vertical axis specifically
            t = min(min_vert_cell, min_hor_cell) + time_one_cell
        else:
            # two sided so we come in at a diagonal blending both axis
            t = (min_vert_cell + min_hor_cell + (2 * time_one_cell ** 2 - (min_vert_cell - min_hor_cell) ** 2) ** 0.5)/2 # blending both using pythageorean theorem
        return t

    def get_neighbhors(self, value_grid, row, col): # getting the neighbhoring cells
        num_rows, num_col = value_grid.shape
        if(row > 0): # checking if current row isnt 0 as -1 cant work
            up = value_grid[row - 1, col]
        else:
            up = np.inf
        if(row < num_rows - 1): # checking if not the max row since down wouldnt work
            down = value_grid[row + 1, col] 
        else:
            down = np.inf
        if(col < num_col - 1): # checking if not the rightmost since right wont work
            right = value_grid[row, col + 1]
        else:
            right = np.inf
        if(col > 0): # checking if not the left most since left wont work
            left = value_grid[row, col - 1]
        else:
            left = np.inf
        return [up, down], [left, right]

    def fast_sweeping_eikonal(self, grid, robot_pos):
        updated_grid = True
        value_grid = np.full(grid.shape, np.inf) # creating a grid for the valeu functions as the input grid only contained speed(using infinity since values need to be as high as possible before being update as they get smaller)
        value_grid[tuple(robot_pos)] = 0
        grid_rows = value_grid.shape[0]
        grid_cols = value_grid.shape[1]
        max_allowed_iterations = 100 # this is to make sure we dont go crazy on compute time
        while(updated_grid and max_allowed_iterations < 100):
            updated_grid = False
            # top left corner(left to right then top to bottom)
            topleft_index = np.array([0,0])
            row_start_index = topleft_index[0]
            col_start_index = topleft_index[1]
            for row in range(row_start_index, grid_rows):
                for col in range(col_start_index, grid_cols):
                    if(grid[row][col] == 0): # checking if the current cell is 0 speed meaning its an obstacle
                        continue
                    vertical_cells_value, horizontal_cells_value = self.get_neighbhors(value_grid, row, col)
                    new_value = self.update_cell(vertical_cells_value, horizontal_cells_value)
                    if( new_value < value_grid[row][col]):
                        value_grid[row][col] = new_value
                        updated_grid = True
            #top right corner(right to left then top to bottom)
            top_right_index = np.array([0, value_grid.shape[1]-1])
            row_start_index = top_right_index[0]
            col_start_index = top_right_index[1]
            for row in range(row_start_index, grid_rows):
                for col in range(col_start_index, -1, -1):
                    if(grid[row][col] == 0): # checking if the current cell is 0 speed meaning its an obstacle
                        continue
                    vertical_cells_value, horizontal_cells_value = self.get_neighbhors(value_grid, row, col)
                    new_value = self.update_cell(vertical_cells_value, horizontal_cells_value)
                    if( new_value < value_grid[row][col]):
                        value_grid[row][col] = new_value
                        updated_grid = True
            #bottom left corner(left to right then bottom to top)
            bottom_left_index = np.array([value_grid.shape[0]-1, 0])
            row_start_index = bottom_left_index[0]
            col_start_index = bottom_left_index[1]
            for row in range(row_start_index, -1, -1):
                for col_start_index in range(col_start_index, grid_cols):
                    if(grid[row][col] == 0): # checking if the current cell is 0 speed meaning its an obstacle
                        continue
                    vertical_cells_value, horizontal_cells_value = self.get_neighbhors(value_grid, row, col)
                    new_value = self.update_cell(vertical_cells_value, horizontal_cells_value)
                    if( new_value < value_grid[row][col]):
                        value_grid[row][col] = new_value
                        updated_grid = True
            # bottom right corner(right to left then bottom to 
            bottom_right_index = value_grid.shape-np.array([1,1]) # subtracting the 1,1 to make it zero index
            row_start_index = bottom_right_index[0]
            col_start_index = bottom_right_index[1]
            for row in range(row_start_index, -1, -1):
                for col_start_index in range(col_start_index, -1, -1):
                    if(grid[row][col] == 0): # checking if the current cell is 0 speed meaning its an obstacle
                        continue
                    vertical_cells_value, horizontal_cells_value = self.get_neighbhors(value_grid, row, col)
                    new_value = self.update_cell(vertical_cells_value, horizontal_cells_value)
                    if( new_value < value_grid[row][col]):
                        value_grid[row][col] = new_value
                        updated_grid = True
            max_allowed_iterations += 1

        return value_grid

    def assign_regions(self, robot_positions, grid): # assigning a region of cells to the robot 
        stacked_robot_times = [] # this is a 3d laying on top all of the travel times for each robot starting position for the whole grid
        for robot_pos in robot_positions:
            stacked_robot_times.append(self.fast_sweeping_eikonal(grid, robot_pos))
        stacked_robot_times = np.array(stacked_robot_times)

        #2d stuff now labeling cells with best robot
        robot_labels = np.argmin(stacked_robot_times, axis = 0) # doing by the robot axis so we find the minimum time from each robot(note: argmin returns an index)
        robot_labels[np.all(np.isinf(stacked_robot_times), axis = 0)] = -1 # assigning -1 to each wall and obstacle which is infinite value which means its unreachable and np.all does an and across is infinite for each robot

        return robot_labels
        
    def move_robots(self, labels, robot_positions): # moving the robots to the centers
        robot_index = 0
        moved = False
        new_robot_positions = []
        for robot_pos in robot_positions:
            region_cells = np.argwhere(labels == robot_index) # we get the index of the cells where the robot is minimum cost to go there
            if(len(region_cells) == 0): # this means there is no cells for it to go to that is optimal
                new_robot_positions.append(robot_pos)
                robot_index += 1
                continue
            center = region_cells.mean(axis = 0) # we find the center by doing the mean of the cell indexes going down each cell(just 2 values for each) since axis is 0
            dists = ((region_cells - center) ** 2).sum(axis = 1) # doing the euclidean distance from each cell to the center then summing up the a^2+b^2 for euclidean through axis = 1
            closest_cell= region_cells[np.argmin(dists)] # finding the index of the closest cell(we dont take the center cell since we want a cell not in obstacle and that isnt some decimal and is owned by the robot)
            new_robot_pos = (int(closest_cell[0]), int(closest_cell[1])) # this is the closest center cell the robot can go to
            if(not(np.array_equal(new_robot_pos, robot_pos))): # comparing if the robots around center position is diff from its current position
                moved = True
            new_robot_positions.append(new_robot_pos) # adding it as the next positions for the robot to go to
            robot_index += 1
        return np.array(new_robot_positions), moved