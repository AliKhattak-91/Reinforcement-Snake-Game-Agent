import torch  # PyTorch: used to turn the state into a tensor and run the network
import random  # Python's random module: random moves while exploring, random training samples
import numpy as np  # NumPy: used to store the state as an array of 0s and 1s
from collections import deque  # deque: a list with a maximum length that drops its oldest items
from game import SnakeGameAI, Direction, Point  # The game, its directions, and the (x, y) point type
from model import Linear_QNet, QTrainer  # The neural network and the class that trains it
from helper import plot  # Function that draws the live training chart

MAX_MEMORY_SIZE = 100_000  # Most past moves kept in the replay memory
BATCH_SIZE = 1000  # How many remembered moves are used in one long-term memory training step
LEARNING_RATE = 0.001  # How big each weight update of the network is

class Agent:  # The AI player: looks at the game, picks moves and learns from the results
    def __init__(self):  # Set up a brand-new agent
        self.numberOfGames = 0  # How many games the agent has played so far
        self.explorationRate = 0  # Epsilon: how much randomness is used when picking a move
        self.discountFactor = 0.9  # Gamma: how much future rewards count compared to immediate ones
        self.replayMemory = deque(maxlen=MAX_MEMORY_SIZE)  # Past moves; the oldest is removed automatically when full
        self.model = Linear_QNet(11, 256, 3)  # Network: 11 state values in, 256 hidden units, 3 actions out
        self.trainer = QTrainer(self.model, learningRate=LEARNING_RATE, discountFactor=self.discountFactor)  # Trainer that updates the network


    def getState(self, game):  # Describe the game as 11 values (0 or 1) that the network can read
        snakeHead = game.snakeBody[0]  # The snake's head is the first body segment
        pointLeft = Point(snakeHead.x - 20, snakeHead.y)  # The cell just left of the head
        pointRight = Point(snakeHead.x + 20, snakeHead.y)  # The cell just right of the head
        pointUp = Point(snakeHead.x, snakeHead.y - 20)  # The cell just above the head
        pointDown = Point(snakeHead.x, snakeHead.y + 20)  # The cell just below the head

        isMovingLeft = game.direction == Direction.LEFT  # True if the snake is moving left
        isMovingRight = game.direction == Direction.RIGHT  # True if the snake is moving right
        isMovingUp = game.direction == Direction.UP  # True if the snake is moving up
        isMovingDown = game.direction == Direction.DOWN  # True if the snake is moving down

        state = [  # The 11 state values, in this order

            # Danger straight ahead: the next cell in the current direction is a wall or the body
            (isMovingRight and game.isCollison(pointRight)) or  # Moving right and the cell to the right is blocked
            (isMovingLeft and game.isCollison(pointLeft)) or  # Moving left and the cell to the left is blocked
            (isMovingUp and game.isCollison(pointUp)) or  # Moving up and the cell above is blocked
            (isMovingDown and game.isCollison(pointDown)),  # Moving down and the cell below is blocked

            # Danger to the right: the cell on the snake's right-hand side is blocked
            (isMovingUp and game.isCollison(pointRight)) or  # Moving up: its right is the screen's right
            (isMovingDown and game.isCollison(pointLeft)) or  # Moving down: its right is the screen's left
            (isMovingLeft and game.isCollison(pointUp)) or  # Moving left: its right is up
            (isMovingRight and game.isCollison(pointDown)),  # Moving right: its right is down

            # Danger to the left: the cell on the snake's left-hand side is blocked
            (isMovingDown and game.isCollison(pointRight)) or  # Moving down: its left is the screen's right
            (isMovingUp and game.isCollison(pointLeft)) or  # Moving up: its left is the screen's left
            (isMovingRight and game.isCollison(pointUp)) or  # Moving right: its left is up
            (isMovingLeft and game.isCollison(pointDown)),  # Moving left: its left is down

            # Current direction of movement (exactly one of these is True)
            isMovingLeft,  # Moving left
            isMovingRight,  # Moving right
            isMovingUp,  # Moving up
            isMovingDown,  # Moving down

            # Where the food is compared to the head
            game.foodPosition.x < game.head.x,  # Food is to the left
            game.foodPosition.x > game.head.x,  # Food is to the right
            game.foodPosition.y < game.head.y,  # Food is above
            game.foodPosition.y > game.head.y  # Food is below
        ]  # End of the state list

        return np.array(state, dtype=int)  # Return the state as an array of 0s and 1s

    def remember(self, state, action, reward, nextState, gameOver):  # Store one move in the replay memory
        self.replayMemory.append((state, action, reward, nextState, gameOver))  # The oldest move is dropped once MAX_MEMORY_SIZE is reached

    def trainLongTermMemory(self):  # Train on a big random batch of past moves (done after each game)
        if len(self.replayMemory) > BATCH_SIZE:  # More moves are stored than one batch needs
            trainingBatch = random.sample(self.replayMemory, BATCH_SIZE)  # Pick BATCH_SIZE random moves (a list of tuples)
        else:  # Not enough moves stored yet
            trainingBatch = self.replayMemory  # Use every stored move

        states, actions, rewards, nextStates, gameOvers = zip(*trainingBatch)  # Split the tuples into one list per field
        self.trainer.trainStep(states,actions, rewards, nextStates, gameOvers)  # Train the network on the whole batch at once

    def trainShortTermMemory(self, state, action, reward, nextState, gameOver):  # Train on the single move just made
        self.trainer.trainStep(state, action, reward, nextState, gameOver)  # One training update for this move

    def getAction(self,state):  # Choose the next move: [straight, right turn, left turn] as a one-hot list
        self.explorationRate = 80 - self.numberOfGames  # Randomness goes down by one with every game played
        chosenAction = [0,0,0]  # Start with no action selected
        if random.randint(0,200) < self.explorationRate:  # With some chance (smaller every game), explore...
            actionIndex = random.randint(0,2)  # ...by picking a random action
            chosenAction[actionIndex] = 1  # Mark that action as chosen
        else:  # Otherwise use what the network has learned
            stateTensor = torch.tensor(state, dtype=torch.float)  # Turn the state into a float tensor
            predictedQvalues = self.model(stateTensor)  # The network's Q value (expected future reward) for each action
            actionIndex = torch.argmax(predictedQvalues).item()  # The action with the highest Q value
            chosenAction[actionIndex] = 1  # Mark that action as chosen

        return chosenAction  # Return the chosen action


def train():  # The main training loop: play games forever and keep learning
    scoreHistory = []  # Score of every game, for the chart
    meanScoreHistory = []  # Average score after every game, for the chart
    totalScore = 0  # Sum of all scores so far (used for the average)
    bestScore = 0  # Highest score reached so far
    agent = Agent()  # Create the AI agent
    game = SnakeGameAI()  # Create the game

    while True:  # Keep training until the window is closed
        oldState = agent.getState(game)  # State before the move
        chosenAction = agent.getAction(oldState)  # The agent's action for this state
        reward, gameOver, score = game.playStep(chosenAction)  # Play one frame with that action
        newState  = agent.getState(game)  # State after the move
        agent.trainShortTermMemory(oldState, chosenAction, reward, newState, gameOver)  # Learn from this single move right away
        agent.remember(oldState, chosenAction, reward, newState, gameOver)  # Save the move in the replay memory for later training

        if gameOver:  # The snake died or ran out of time
            game.reset()  # Start a new game
            agent.numberOfGames += 1  # Count the finished game
            agent.trainLongTermMemory()  # Train on a batch of past moves

            if score > bestScore:  # A new best score
                bestScore = score  # Remember the new best
                agent.model.save()  # Save the network that reached it

            print("Game: ", agent.numberOfGames, "Score: ", score, "Record: ", bestScore)  # Show progress in the terminal

            scoreHistory.append(score)  # Add this game's score to the chart data
            totalScore += score  # Add it to the running total
            meanScore = totalScore / agent.numberOfGames  # Average score over all games
            meanScoreHistory.append(meanScore)  # Add the average to the chart data
            plot(scoreHistory, meanScoreHistory)  # Redraw the chart

if __name__ == "__main__":  # Only run when this file is started directly (not when imported)
    train()  # Start training