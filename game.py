import pygame # Pygame Lib: Draws the window, handles the clock and keyboard/window events
import random # Python's random module: used to pick random food positions
from enum import Enum # Enum Base class: lets us define a fixed set of name directions
from collections import namedtuple # namedtuple: a lightweight class with named field (2D -> x,y points)
import numpy as np # Numpy: used here to compare the action list against the possible actions

pygame.init() # Start up every Pygame module (display, fonts, event) before using them
scoreFont = pygame.font.SysFont("arial.ttf", 25) # Font (size 25) used to draw the score text on screen

# Overview of what this game class offers the AI agent:
# Reset                                                 -> start a new game after the snake dies
# Reward                                                -> +10 for eating food, -10 for dying, 0 otherwise
# Play(action) -> direction                             -> The agent's action is turned into a new direction
# game_iteration                                        -> counts frames so a game that loops forever can be stopped
# is_collision                                          -> tells whether a point hits a wall or the snake's own body

class Direction(Enum): # the four directions the snake can move in 
    RIGHT = 1 # Moving towards the right edge of the screen
    LEFT = 2 # Moving towards the left edge of the screen
    UP = 3 # Moving towards the top edge of the screen
    DOWN = 4 # Moving towards the bottom edge of the screen

Point = namedtuple("Point", 'x,y') # a position on the screen in pixels, with field .x and .y

# RGB colors (red, green, blue), each value from 0 to 255
WHITE = (255,255,255) # used for score text
RED = (200,0,0) # used for the food
SNAKE_OUTER_BLUE = (0,0,255) # the outer square of each snake segment
SNAKE_INNER_BLUE = (0,100,255) # the inner square of each snake segment
BLACK = (0,0,0) # the background color

BLOCK_SIZE = 20 # size in pixel of one grid cell (one snake segment or one food)
GAME_SPEED_FPS = 20 # how many frames (moves) per second the game runs at

class SnakeGameAI: # the snake game, controlled by the ai agent instead of a keyboard

    # Create the game window (Default 640x480 pixels)
    def __init__(self, screenWidth=640,screenHeight=480): 
        self.screenWidth = screenWidth # Remember the window width in pixels
        self.screenHeight = screenHeight # Remember the window height in pixels
        # Set up the display window
        self.screen = pygame.display.set_mode((self.screenWidth, self.screenHeight)) # Open the window we draw on
        pygame.display.set_caption("Snake") # Text shown in the window's title bar
        self.frameClock = pygame.time.Clock() # Clock used to limit the game to GAME_SPEED_FPS frames per seconds
        self.reset() # Put the snake, score, and food in their starting state

    def reset(self): # Start a fresh game (called at the start and after every game over)
        # Set up the starting game state
        self.direction = Direction.RIGHT # The snake starts by moving to the right

        self.head = Point(self.screenWidth/2, self.screenHeight/2) # the snake's head starts in the middel of the screen
        self.snakeBody = [self.head, # the body is a list of points, index 0 is the head
                          Point(self.head.x - BLOCK_SIZE, self.head.y), # Second segment: one block to the left of the head
                          Point(self.head.x - (2*BLOCK_SIZE), self.head.y)] # Third segment: two blocks to the left of the head

        self.score = 0 # No food eaten yet
        self.foodPosition = None # No food yet, it is placed on the next line
        self.placeFood() # Put the food on a random empty cell
        self.frameCount = 0 # number of frames played in this game (used to stop endless loop)

    def placeFood(self): # Put the food on a random grid cell that the snake does not cover 
        foodX = random.randint(0, (self.screenWidth - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE # Random Column, coverted to pixels
        foodY = random.randint(0, (self.screenHeight - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE # Random Row, coverted to pixels

        self.foodPosition = Point(foodX, foodY) # Stores the new location of the food
        if self.foodPosition in self.snakeBody: # If the food landed on the snake
            self.placeFood() # try again with a new random position

        
    def playStep(self, action): # play one frame using the agent's action, return (reward, game_over, score)
        self.frameCount += 1 # One more frame has been played

        # 1. Handle window events
        for pygameEvent in pygame.event.get(): # Go through every event pygame has recieved since the last frame
            if pygameEvent.type == pygame.QUIT: # the user clicked on the window's close button
                pygame.quit() # Shut down Pygame
                quit() # exit the pythoin program

        # 2. Move the Snake
        self.move(action) # work out the new head position from the action
        self.snakeBody.insert(0, self.head) # add the new head to the front of the body

        # 3. Check whether the game is over
        reward = 0 # Default reward when nothing specials happen
        gameOver = False 
        if self.isCollison() or self.frameCount > 100*len(self.snakeBody): # hit a wall/itself or took too long without progress
            gameOver = True
            reward = -10 
            return reward, gameOver, self.score
        
        # 4. Eat the food, or just move forward
        if self.head == self.foodPosition: # the head reached the food
            self.score += 1 # increase the score
            reward = 10 # reward the agent for eating
            self.placeFood() # place a new piece of food (the tail is kept, so the snake grows)
        else: # the head did not reach the food
            self.snakeBody.pop() # Remove the tail so the snake keeps the same length
        # 5. Redraw the screen and wait for the next frame
        self.updateUi() # Draw the snake, food, and score
        self.frameClock.tick(GAME_SPEED_FPS) # Wait so the game runs at GAME_SPEED_FPS frames per second
        # 6. Report the result of this frame
        return reward, gameOver, self.score # Give the reward, gameOver flag and score back to the agent


    def isCollison(self, pointToCheck=None): # True if the point hits a wall or the snake's body
        if pointToCheck is None: # no point was given
            pointToCheck = self.head # so check the snake's own head

        # hits a wall (goes outside the screen)
        if pointToCheck.x > self.screenWidth - BLOCK_SIZE or pointToCheck.x < 0 or pointToCheck.y > self.screenHeight - BLOCK_SIZE or pointToCheck.y < 0:
            return True # it is a collsion

        # hits the snake's own body
        if pointToCheck in self.snakeBody[1:]: # the point is on a body segment (the head iteself is skipped)
            return True
        return False # no wall or no body collision: snake is safe
    
    def updateUi(self): # Draw everything for the current frame
        self.screen.fill(BLACK) # Clear the screen with background color

        for bodySegment in self.snakeBody: # Draw each segment of the snake
            pygame.draw.rect(self.screen, SNAKE_OUTER_BLUE, pygame.Rect(bodySegment.x, bodySegment.y, BLOCK_SIZE, BLOCK_SIZE)) # Outer dark blue square
            pygame.draw.rect(self.screen, SNAKE_INNER_BLUE, pygame.Rect(bodySegment.x+4, bodySegment.y+4, 12,12)) # Inner light blue square ( 12 x 12 , offset by 4)

        pygame.draw.rect(self.screen, RED, pygame.Rect(self.foodPosition.x, self.foodPosition.y, BLOCK_SIZE, BLOCK_SIZE)) # Draw teh food as a red square

        scoreTextSurface = scoreFont.render("Score: " + str(self.score), True, WHITE) # Turn the score text into an image (anti aliased, white)
        self.screen.blit(scoreTextSurface, [0,0]) # Paste the score imaghe in the top left corner
        pygame.display.flip() # show the finished frame on the window

    def move(self, action): # Turn the action into a new direction and compute the new head position
        # the action is one of 
        #   [1,0,0] = go straight
        #   [0,1,0] = turn right
        #   [0,0,1] = turn left

        directionClockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP] # Directions in clockwise order
        currentDirectionIndex = directionClockwise.index(self.direction) # Where the current direction sits in that left        

        if np.array_equal(action, [1,0,0]): # Go Straight Action
            newDirection = directionClockwise[currentDirectionIndex] # Keep the same direction 
        elif np.array_equal(action, [0,1,0]): # Turn Right Action
            nextDirectionIndex = (currentDirectionIndex + 1) % 4 # One Step ClockWise (Wraps around after UP)
            newDirection = directionClockwise[nextDirectionIndex] # right turn: Right -> Down -> Left -> Up
        else: # Turn Left Action
            nextDirectionIndex = (currentDirectionIndex - 1 ) % 4 # One Step ClockWise (wraps around)
            newDirection = directionClockwise[nextDirectionIndex] # left turn: right -> up -> left -> down

        self.direction = newDirection # Save the new direction

        newHeadX = self.head.x # Start from current head x position
        newHeadY = self.head.y # Start from current head y position

        if self.direction == Direction.RIGHT: # moving right
            newHeadX += BLOCK_SIZE # Move one block to the right
        elif self.direction == Direction.LEFT: # moving left
            newHeadX -= BLOCK_SIZE # move one block to the left
        elif self.direction == Direction.DOWN: # moving down
            newHeadY += BLOCK_SIZE # move one block down (y grows downwards on the screen)
        elif self.direction == Direction.UP: # moving up
            newHeadY -= BLOCK_SIZE # move one block up

        self.head = Point(newHeadX, newHeadY) # Store the new head position

            
