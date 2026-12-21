import torch  # PyTorch: loads the trained network and runs it
import pygame  # Pygame library (the game itself uses it in game.py)
from game import SnakeGameAI, Direction, Point  # The game, its directions, and the (x, y) point type
from model import Linear_QNet  # The neural network class
import numpy as np  # NumPy: stores the state as an array of 0s and 1s

class AIPlayer:  # Plays using an already-trained network (no learning, no random moves)
    def __init__(self):  # Load the trained network
        self.model = Linear_QNet(11, 256, 3)  # Same shape as training: 11 inputs, 256 hidden, 3 actions
        self.model.load_state_dict(torch.load("model/model.pth"))  # Load the trained weights
        self.model.eval()  # Switch to evaluation (playing) mode

    def getAction(self, state):  # Pick the action the network rates highest
        stateTensor = torch.tensor(state, dtype=torch.float)  # State as a float tensor
        predictedQvalues = self.model(stateTensor)  # Q value for each action
        actionIndex = torch.argmax(predictedQvalues).item()  # Action with the highest Q value
        chosenAction = [0, 0, 0]  # No action selected yet
        chosenAction[actionIndex] = 1  # Mark the best action
        return chosenAction  # [straight, right turn, left turn]

def getState(game):  # Describe the game as 11 values (0 or 1); same as Agent.getState
    snakeHead = game.snakeBody[0]  # The head is the first body segment
    pointLeft = Point(snakeHead.x - 20, snakeHead.y)  # Cell left of the head
    pointRight = Point(snakeHead.x + 20, snakeHead.y)  # Cell right of the head
    pointUp = Point(snakeHead.x, snakeHead.y - 20)  # Cell above the head
    pointDown = Point(snakeHead.x, snakeHead.y + 20)  # Cell below the head

    isMovingLeft = game.direction == Direction.LEFT  # Moving left?
    isMovingRight = game.direction == Direction.RIGHT  # Moving right?
    isMovingUp = game.direction == Direction.UP  # Moving up?
    isMovingDown = game.direction == Direction.DOWN  # Moving down?

    state = [
        # Danger straight ahead
        (isMovingRight and game.isCollison(pointRight)) or
        (isMovingLeft and game.isCollison(pointLeft)) or
        (isMovingUp and game.isCollison(pointUp)) or
        (isMovingDown and game.isCollison(pointDown)),

        # Danger to the right
        (isMovingUp and game.isCollison(pointRight)) or
        (isMovingDown and game.isCollison(pointLeft)) or
        (isMovingLeft and game.isCollison(pointUp)) or
        (isMovingRight and game.isCollison(pointDown)),

        # Danger to the left
        (isMovingDown and game.isCollison(pointRight)) or
        (isMovingUp and game.isCollison(pointLeft)) or
        (isMovingRight and game.isCollison(pointUp)) or
        (isMovingLeft and game.isCollison(pointDown)),

        # Current direction (exactly one is True)
        isMovingLeft,
        isMovingRight,
        isMovingUp,
        isMovingDown,

        # Where the food is compared to the head
        game.foodPosition.x < game.head.x,  # Food is left
        game.foodPosition.x > game.head.x,  # Food is right
        game.foodPosition.y < game.head.y,  # Food is above
        game.foodPosition.y > game.head.y   # Food is below
    ]

    return np.array(state, dtype=int)  # State as an array of 0s and 1s

def play():  # Watch the trained AI play, game after game
    game = SnakeGameAI()  # Create the game
    aiPlayer = AIPlayer()  # Create the AI player

    while True:  # Keep playing until the window is closed
        state = getState(game)  # Read the current state
        chosenAction = aiPlayer.getAction(state)  # AI chooses a move
        reward, gameOver, score = game.playStep(chosenAction)  # Play one frame

        if gameOver:  # The snake died or ran out of time
            print("Game over. Score:", score)  # Show the final score
            game.reset()  # Start a new game

if __name__ == "__main__":  # Only run when started directly
    play()  # Start watching the AI play