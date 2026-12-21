import pygame  # Pygame library: window, drawing, keyboard and clock
import torch  # PyTorch: loads and runs the trained AI network
import random  # Python's random module: used to pick random food positions
import numpy as np  # NumPy: used for the state array and to compare actions
from collections import namedtuple  # namedtuple: a lightweight class with named fields (used for x, y points)
from enum import Enum  # Enum base class: lets us define a fixed set of named directions
from model import Linear_QNet  # The neural network class

pygame.init()  # Start up every Pygame module (display, fonts, events, ...) before using them
scoreFont = pygame.font.SysFont('arial.ttf', 25)  # Font (size 25) used to draw the scores on screen

# The four directions a snake can move in
class Direction(Enum):  # Same directions as in game.py
    RIGHT = 1  # Moving towards the right edge of the screen
    LEFT = 2  # Moving towards the left edge of the screen
    UP = 3  # Moving towards the top edge of the screen
    DOWN = 4  # Moving towards the bottom edge of the screen

Point = namedtuple('Point', 'x, y')  # A position on the screen in pixels, with fields .x and .y

# RGB colours (red, green, blue), each value from 0 to 255
WHITE = (255, 255, 255)  # White: inner square of each segment and the score text
RED = (200, 0, 0)  # Red: the food
HUMAN_SNAKE_BLUE = (0, 0, 255)  # Blue: the human player's snake
AI_SNAKE_GREEN = (0, 255, 0)  # Green: the AI's snake
BLACK = (0, 0, 0)  # Black: the background colour

BLOCK_SIZE = 20  # Size in pixels of one grid cell (one snake segment or one food)
GAME_SPEED_FPS = 15  # How many frames (moves) per second the game runs at

# One snake (used for both the human player and the AI)
class Snake:  # Holds a snake's position, body, colour, score and controller
    def __init__(self, startX, startY, color, isAi=False, model=None):  # Create a snake whose head starts at (startX, startY)
        self.direction = Direction.RIGHT  # Every snake starts by moving to the right
        self.head = Point(startX, startY)  # Starting position of the head
        self.snakeBody = [self.head, Point(startX - BLOCK_SIZE, startY), Point(startX - 2 * BLOCK_SIZE, startY)]  # Head plus two segments to its left
        self.color = color  # Colour used to draw this snake
        self.score = 0  # Food eaten by this snake
        self.isAlive = True  # Becomes False when the snake crashes
        self.isAi = isAi  # True if this snake is controlled by the AI
        self.model = model  # The trained network (only for the AI snake)

    def move(self, action):  # Turn according to the action, then add a new head one block ahead
        directionsClockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]  # Directions in clockwise order
        currentDirectionIndex = directionsClockwise.index(self.direction)  # Where the current direction sits in that list

        if np.array_equal(action, [1, 0, 0]):  # Action is "go straight"
            newDirection = directionsClockwise[currentDirectionIndex]  # Keep the same direction
        elif np.array_equal(action, [0, 1, 0]):  # Action is "turn right"
            newDirection = directionsClockwise[(currentDirectionIndex + 1) % 4]  # One step clockwise
        else:  # Action is "turn left" ([0, 0, 1])
            newDirection = directionsClockwise[(currentDirectionIndex - 1) % 4]  # One step counter-clockwise

        self.direction = newDirection  # Save the new direction
        newHeadX, newHeadY = self.head.x, self.head.y  # Start from the current head position

        if self.direction == Direction.RIGHT:  # Moving right
            newHeadX += BLOCK_SIZE  # Move one block to the right
        elif self.direction == Direction.LEFT:  # Moving left
            newHeadX -= BLOCK_SIZE  # Move one block to the left
        elif self.direction == Direction.DOWN:  # Moving down
            newHeadY += BLOCK_SIZE  # Move one block down (y grows downwards on screen)
        elif self.direction == Direction.UP:  # Moving up
            newHeadY -= BLOCK_SIZE  # Move one block up

        self.head = Point(newHeadX, newHeadY)  # Store the new head position
        self.snakeBody.insert(0, self.head)  # Add the new head to the front of the body (the tail is removed later)

    def isCollision(self, pointToCheck=None):  # True if the point hits a wall or this snake's own body
        if pointToCheck is None:  # No point was given...
            pointToCheck = self.head  # ...so check this snake's head
        if pointToCheck.x > 800 - BLOCK_SIZE or pointToCheck.x < 0 or pointToCheck.y > 600 - BLOCK_SIZE or pointToCheck.y < 0:  # Outside the 800 x 600 window
            return True  # It is a collision
        if pointToCheck in self.snakeBody[1:]:  # The point is on one of this snake's body segments (head skipped)
            return True  # It is a collision
        return False  # No wall and no body: safe

    def getState(self, foodPosition):  # Describe the game as 11 values (0 or 1) for the AI network
        snakeHead = self.head  # The snake's head
        pointLeft = Point(snakeHead.x - 20, snakeHead.y)  # The cell just left of the head
        pointRight = Point(snakeHead.x + 20, snakeHead.y)  # The cell just right of the head
        pointUp = Point(snakeHead.x, snakeHead.y - 20)  # The cell just above the head
        pointDown = Point(snakeHead.x, snakeHead.y + 20)  # The cell just below the head

        isMovingLeft = self.direction == Direction.LEFT  # True if the snake is moving left
        isMovingRight = self.direction == Direction.RIGHT  # True if the snake is moving right
        isMovingUp = self.direction == Direction.UP  # True if the snake is moving up
        isMovingDown = self.direction == Direction.DOWN  # True if the snake is moving down

        state = [  # The 11 state values, in this order
            # Danger straight ahead: the next cell in the current direction is a wall or the body
            (isMovingRight and self.isCollision(pointRight)) or  # Moving right and the cell to the right is blocked
            (isMovingLeft and self.isCollision(pointLeft)) or  # Moving left and the cell to the left is blocked
            (isMovingUp and self.isCollision(pointUp)) or  # Moving up and the cell above is blocked
            (isMovingDown and self.isCollision(pointDown)),  # Moving down and the cell below is blocked

            # Danger to the right: the cell on the snake's right-hand side is blocked
            (isMovingUp and self.isCollision(pointRight)) or  # Moving up: its right is the screen's right
            (isMovingDown and self.isCollision(pointLeft)) or  # Moving down: its right is the screen's left
            (isMovingLeft and self.isCollision(pointUp)) or  # Moving left: its right is up
            (isMovingRight and self.isCollision(pointDown)),  # Moving right: its right is down

            # Danger to the left: the cell on the snake's left-hand side is blocked
            (isMovingDown and self.isCollision(pointRight)) or  # Moving down: its left is the screen's right
            (isMovingUp and self.isCollision(pointLeft)) or  # Moving up: its left is the screen's left
            (isMovingRight and self.isCollision(pointUp)) or  # Moving right: its left is up
            (isMovingLeft and self.isCollision(pointDown)),  # Moving left: its left is down

            # Current direction of movement (exactly one of these is True)
            isMovingLeft,  # Moving left
            isMovingRight,  # Moving right
            isMovingUp,  # Moving up
            isMovingDown,  # Moving down

            # Where the food is compared to the head
            foodPosition.x < snakeHead.x,  # Food is to the left
            foodPosition.x > snakeHead.x,  # Food is to the right
            foodPosition.y < snakeHead.y,  # Food is above
            foodPosition.y > snakeHead.y  # Food is below
        ]  # End of the state list

        return np.array(state, dtype=int)  # Return the state as an array of 0s and 1s

def generateFood(allSnakes):  # Pick a random cell that no snake is on
    while True:  # Keep trying until a free cell is found
        foodX = random.randint(0, (800 - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE  # Random column, converted to pixels
        foodY = random.randint(0, (600 - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE  # Random row, converted to pixels
        foodPosition = Point(foodX, foodY)  # The candidate food position
        if not any(foodPosition in eachSnake.snakeBody for eachSnake in allSnakes):  # No snake covers this cell
            return foodPosition  # Use it

def drawSnake(screen, snake):  # Draw one snake on the screen
    for bodySegment in snake.snakeBody:  # Go through each segment of the snake
        pygame.draw.rect(screen, snake.color, pygame.Rect(bodySegment.x, bodySegment.y, BLOCK_SIZE, BLOCK_SIZE))  # Outer square in the snake's colour
        pygame.draw.rect(screen, WHITE, pygame.Rect(bodySegment.x + 4, bodySegment.y + 4, 12, 12))  # Small white inner square

def showScores(screen, humanSnake, aiSnake):  # Draw both scores at the top of the screen
    scoreTextSurface = scoreFont.render(f"Human: {humanSnake.score}    AI: {aiSnake.score}", True, WHITE)  # Turn the score text into an image
    screen.blit(scoreTextSurface, [10, 10])  # Paste it near the top-left corner

def showWinner(humanSnake, aiSnake):  # Print who won in the terminal
    print("\nGAME OVER")  # Header line
    if not humanSnake.isAlive and not aiSnake.isAlive:  # Both snakes crashed on the same frame
        print("It's a tie! Both snakes crashed.")  # Announce a tie
    elif not humanSnake.isAlive:  # Only the human crashed
        print("AI wins! The human crashed.")  # The AI wins because it survived
    elif not aiSnake.isAlive:  # Only the AI crashed
        print("Human wins! The AI crashed.")  # The human wins because they survived
    elif humanSnake.score > aiSnake.score:  # No crash, so someone reached 20 and the human has more points
        print("Human wins!")  # Announce the human win
    elif aiSnake.score > humanSnake.score:  # The AI has more points
        print("AI wins!")  # Announce the AI win
    else:  # Same score
        print("It's a tie!")  # Announce a tie

def main():  # Run one Human vs AI match
    screen = pygame.display.set_mode((800, 600))  # Open an 800 x 600 window
    pygame.display.set_caption("Snake: Human vs AI")  # Text shown in the window's title bar
    frameClock = pygame.time.Clock()  # Clock used to limit the game to GAME_SPEED_FPS frames per second

    aiModel = Linear_QNet(11, 256, 3)  # Same network shape as in training
    aiModel.load_state_dict(torch.load('model/model.pth'))  # Load the trained weights from the file
    aiModel.eval()  # Switch the network to evaluation (playing) mode

    humanSnake = Snake(100, 100, HUMAN_SNAKE_BLUE)  # Human snake: starts at (100, 100), blue
    aiSnake = Snake(500, 100, AI_SNAKE_GREEN, isAi=True, model=aiModel)  # AI snake: starts at (500, 100), green, uses the network

    allSnakes = [humanSnake, aiSnake]  # Both snakes, for loops and food placement
    foodPosition = generateFood(allSnakes)  # Place the first food

    isRunning = True  # The match is in progress
    while isRunning:  # One loop = one frame
        screen.fill(BLACK)  # Clear the screen with the background colour

       # Human input: the arrow keys set the direction directly
        pressedKeys = pygame.key.get_pressed()  # Which keys are held down right now

        if pressedKeys[pygame.K_LEFT] and humanSnake.direction != Direction.RIGHT:  # Left arrow, and not reversing from right
            humanSnake.direction = Direction.LEFT  # Go left
        elif pressedKeys[pygame.K_RIGHT] and humanSnake.direction != Direction.LEFT:  # Right arrow, and not reversing from left
            humanSnake.direction = Direction.RIGHT  # Go right
        elif pressedKeys[pygame.K_UP] and humanSnake.direction != Direction.DOWN:  # Up arrow, and not reversing from down
            humanSnake.direction = Direction.UP  # Go up
        elif pressedKeys[pygame.K_DOWN] and humanSnake.direction != Direction.UP:  # Down arrow, and not reversing from up
            humanSnake.direction = Direction.DOWN  # Go down

        # The human snake always moves straight in its (possibly new) direction
        goStraightAction = [1, 0, 0]  # The "go straight" action
        humanSnake.move(goStraightAction)  # Move the human snake one block


        # AI move
        state = aiSnake.getState(foodPosition)  # Read the AI snake's state
        stateTensor = torch.tensor(state, dtype=torch.float)  # Turn the state into a float tensor
        predictedQvalues = aiSnake.model(stateTensor)  # The network's Q value for each action
        actionIndex = torch.argmax(predictedQvalues).item()  # The action with the highest Q value
        chosenAction = [0, 0, 0]  # Start with no action selected
        chosenAction[actionIndex] = 1  # Mark the best action as chosen
        aiSnake.move(chosenAction)  # Move the AI snake one block

        # Eating food
        for eachSnake in allSnakes:  # Check both snakes
            if eachSnake.head == foodPosition:  # This snake's head reached the food
                eachSnake.score += 1  # Give it a point
                foodPosition = generateFood(allSnakes)  # Place new food (the tail is kept, so the snake grows)
            else:  # It did not reach the food
                eachSnake.snakeBody.pop()  # Remove the tail so it keeps the same length

        # Win condition: first to 20 points
        if humanSnake.score >= 20 or aiSnake.score >= 20:  # One snake reached 20 points
            showWinner(humanSnake, aiSnake)  # Print the result
            isRunning = False  # Stop the match
            break  # Leave the game loop now

        # Check crashes
        for eachSnake in allSnakes:  # Check both snakes
            if eachSnake.isCollision():  # Hit a wall or its own body
                eachSnake.isAlive = False  # Mark it as dead

        if not humanSnake.isAlive or not aiSnake.isAlive:  # One of the snakes died
            showWinner(humanSnake, aiSnake)  # Print the result
            isRunning = False  # Stop the match
            break  # Leave the game loop now

        drawSnake(screen, humanSnake)  # Draw the human snake
        drawSnake(screen, aiSnake)  # Draw the AI snake
        pygame.draw.rect(screen, RED, pygame.Rect(foodPosition.x, foodPosition.y, BLOCK_SIZE, BLOCK_SIZE))  # Draw the food
        showScores(screen, humanSnake, aiSnake)  # Draw the scores

        pygame.display.flip()  # Show the finished frame on the window
        frameClock.tick(GAME_SPEED_FPS)  # Wait so the game runs at GAME_SPEED_FPS frames per second

        for pygameEvent in pygame.event.get():  # Go through every window event received this frame
            if pygameEvent.type == pygame.QUIT:  # The user clicked the window's close button
                isRunning = False  # Stop the match
                break  # Stop checking events

    pygame.time.wait(3000)  # Keep the window open for 3 seconds so the result can be seen
    pygame.quit()  # Shut down Pygame

if __name__ == "__main__":  # Only run when this file is started directly (not when imported)
    main()  # Start the match