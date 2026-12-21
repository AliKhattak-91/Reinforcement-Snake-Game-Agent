# Reinforcement Learning Snake Game

A Snake game where the snake teaches itself to play. It uses **Deep Q-Learning**, a reinforcement learning method. The snake starts out moving almost at random. It gets a reward for eating food and a penalty for dying, and after every game it gets a little better. Over many games it learns to play well on its own.

You can also watch the trained AI play, or play against it yourself.

## Features

- **Self-learning AI:** a small neural network learns to play Snake with no hard-coded strategy.
- **Live training chart:** shows the score of every game and the running average while the AI trains.
- **Automatic saving:** the best model so far is saved to `model/model.pth`.
- **Watch mode:** watch the trained AI play game after game.
- **Human vs AI mode:** play against the trained AI with the arrow keys.

## How it works

### The learning loop

Every frame of training goes through the same steps:

1. **Look:** the agent reads the current **state** of the game (see below).
2. **Decide:** it chooses an **action**. Early on it often picks a random action to explore. As it plays more games it relies more on its neural network.
3. **Act:** the game moves the snake and returns a **reward**:
   - `+10` for eating food
   - `-10` for dying (hitting a wall or itself, or taking too long)
   - `0` otherwise
4. **Learn right away (short-term memory):** the network is trained on this single move.
5. **Remember:** the move is stored in a replay memory that holds up to 100,000 moves.
6. **After each game (long-term memory):** the network is trained on a random batch of up to 1,000 past moves. The game restarts, and the model is saved if it set a new record.

```
 ┌──────────────┐  state   ┌──────────────┐  action  ┌──────────────┐
 │  Snake game  │ ───────▶ │    Agent     │ ───────▶ │  Snake game  │
 │  (game.py)   │          │  (agent.py)  │          │  moves snake │
 └──────────────┘          └──────────────┘          └──────┬───────┘
        ▲                         ▲                         │
        │                         │   reward, gameOver      │
        │                         └─────────────────────────┤
        │                                                   │
        └──────────────── next frame ◀──────────────────────┘
```

### The state (11 values)

The snake doesn't see the whole board. It sees 11 yes/no values:

| # | Value | Meaning |
|---|---|---|
| 1 | Danger straight | The next cell ahead is a wall or the snake's body |
| 2 | Danger right | The cell to the snake's right is blocked |
| 3 | Danger left | The cell to the snake's left is blocked |
| 4–7 | Direction | Moving left, right, up or down (exactly one is true) |
| 8–11 | Food location | Food is to the left, right, above or below the head |

### The action (3 choices)

| Action | Meaning |
|---|---|
| `[1, 0, 0]` | Go straight |
| `[0, 1, 0]` | Turn right |
| `[0, 0, 1]` | Turn left |

### The neural network

`Linear_QNet` is a small feed-forward network:

```
11 inputs (state) ──▶ 256 hidden units (ReLU) ──▶ 3 outputs (one Q value per action)
```

A **Q value** is the network's estimate of the total future reward for taking an action. The agent picks the action with the highest Q value.

The network is trained with the **Bellman equation**:

```
newQ = reward + discountFactor * max(Q values of the next state)
```

If the game is over, `newQ` is just `reward`. The loss is the mean squared error between the predicted and target Q values, and it is minimised with the Adam optimiser.

### Exploration vs exploitation

The exploration rate is `80 - numberOfGames`. In each move, a random number from 0 to 200 is compared with it. If the number is smaller, the agent makes a random move. So the agent explores a lot in its first games, and after 80 games it only uses what it has learned.

## Project structure

```
RL/
├── agent.py           # The AI agent and the training loop (run this to train)
├── game.py            # The Snake game the AI plays (SnakeGameAI)
├── model.py           # The neural network (Linear_QNet) and its trainer (QTrainer)
├── helper.py          # Draws the live training chart
├── play_ai.py         # Watch the trained AI play
├── human_vs_ai.py     # Play against the trained AI
├── requirements.txt   # Python packages to install
├── model/
│   └── model.pth      # Saved weights of the best model (created by training)
└── README.md
```

## Requirements

- Python 3.9 or newer
- The packages in `requirements.txt`: pygame, torch, numpy, matplotlib and ipython

## Setup on Windows

Open PowerShell or Command Prompt in the project folder and run these commands one at a time.

1. Create a virtual environment:

```
python -m venv venv
```

2. Activate it. In PowerShell:

```
venv\Scripts\Activate.ps1
```

Or in Command Prompt:

```
venv\Scripts\activate.bat
```

If PowerShell says running scripts is disabled, run this once and then activate again:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

3. Install the packages:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

When you're done, leave the virtual environment with `deactivate`.

## Setup on macOS / Linux

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

Make sure the virtual environment is active first.

### 1. Train the AI

```
python agent.py
```

A game window and a training chart open. Each finished game prints a line to the terminal:

```
Game:  57 Score:  12 Record:  21
```

Training runs until you close the window. Every time the AI sets a new record, the model is saved to `model/model.pth`.

### 2. Watch the trained AI

```
python play_ai.py
```

The AI plays game after game using the saved model, with no randomness and no more learning.

### 3. Play against the AI

```
python human_vs_ai.py
```

- You are the **blue** snake and the AI is the **green** snake.
- Use the **arrow keys** to steer.
- The match ends when one snake dies or when one snake reaches 20 points.

`play_ai.py` and `human_vs_ai.py` need `model/model.pth`, so train the AI first if that file is missing.

## Settings you can change

| Setting | File | Default | What it does |
|---|---|---|---|
| `MAX_MEMORY_SIZE` | agent.py | 100,000 | Most past moves kept in replay memory |
| `BATCH_SIZE` | agent.py | 1,000 | Moves used in each long-term memory training step |
| `LEARNING_RATE` | agent.py | 0.001 | How big each weight update is |
| `discountFactor` | agent.py | 0.9 | How much future rewards count |
| `GAME_SPEED_FPS` | game.py | 20 | Training game speed. Raise it to train faster |
| `GAME_SPEED_FPS` | human_vs_ai.py | 15 | Speed of the human vs AI match |

## Tips

- Raising `GAME_SPEED_FPS` in `game.py` (for example to 100 or more) speeds up training a lot.
- Scores vary a lot from game to game. The average score line on the chart is the better sign of progress.
- To start training from scratch, delete `model/model.pth`.