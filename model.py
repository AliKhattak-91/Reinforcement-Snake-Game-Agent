import torch  # PyTorch: tensors, automatic gradiants, and saving/loading models
import torch.nn as nn # Neural network building block (layers, loss function)
import torch.optim as optim # Optimiser that updates the network's weight (here: Adam)
import torch.nn.functional as F # Functions used inside the network(ReLU Activation)
import os # OS helpers: used to create the folder the model is saved in

class Linear_QNet(nn.Module): # A small neural network that preducts a Q value (expected furture reward) for each action
    def __init__(self, inputSize, hiddenSize, outputSize): # State Input : 11 state inputs, 256 hidden units, 3 Actions out 
        super().__init__() # Set up the PyTorch Module Base Class

        self.linear1 = nn.Linear(inputSize, hiddenSize) # First layer: state input -> hidden layer
        self.linear2 = nn.Linear(hiddenSize, outputSize) # Second layer: hidden layer -> one Q value per action

    def forward(self, inputState): # Run a state through the netweok and return the Q values
        hiddenActivites = F.relu(self.linear1(inputState)) # First layer, then RelU(negative values becomes 0)
        qValues = self.linear2(hiddenActivites) # Second layers gives the Q value for each of the 3 actions
        return qValues # Return the predicted Q Values
    
    def save(self, fileName = "model.pth"): # Save the network's weight to ./model/<fileName>
        modelFolderPath = "./model" # Folder where the model file is kept
        if not os.path.exists(modelFolderPath): # if the folder does not exist yet
            os.makedirs(modelFolderPath) # create it

        filePath = os.path.join(modelFolderPath, fileName) # Full path that is ./model/model.pth
        torch.save(self.state_dict(), filePath) # write all layers weight to that file

class QTrainer: # Trains the network with the Q Learning (Bellman Equation) update
    def __init__(self, model, learningRate, discountFactor): # model to train, step size, and how much future rewards count
        self.learningRate = learningRate # How big each weight update is
        self.discountFactor = discountFactor # Gamma: How much a future reward is worth compared to an immediate one
        self.model = model # the network being trained
        self.optimizer = optim.Adam(model.parameters(), lr=self.learningRate) # Adam optimizer that updates the network's weights
        self.lossFunction = nn.MSELoss() # Mean Squared error between target Q values and predicted Q values

    def trainStep(self,state,action, reward, nextState, gameOver): # One training updates on one sample or a batch
        state = torch.tensor(state, dtype = torch.float) # Convert the state(s) to a float tensor
        nextState = torch.tensor(nextState, dtype=torch.float) # Convert the nextState(s) to a float tensor
        action = torch.tensor(action, dtype=torch.long) # Convert the action(s) to an integer tensor
        reward = torch.tensor(reward, dtype=torch.float) # Convert the reward(s) to an integer tensor

        # A batch has shape(numberOfSamples, ValuesPerSample)

        if len(state.shape) == 1: # Only one sample was given (no batch dimension)
            # Turn it into a batch of one: shape(1, valuesPerSample)
            state = torch.unsqueeze(state,0) # add the batch dimension to the state
            nextState = torch.unsqueeze(nextState,0) # add the batch dimension to the next state
            action = torch.unsqueeze(action, 0) # add the batch dimension to the action
            reward = torch.unsqueeze(reward, 0) # add the batch dimension to the reward
            gameOver = (gameOver, ) # Wrap the single gameOver flag in a tuple so that can be looped over

        # 1. Predicted Q value for the current state(s)
        predictedQvalues = self.model(state) # Ask the network for the Q values of every action

        targetQvalues = predictedQvalues.clone() # Copy the predictions, only the taken actions value will be changed
        for sampleIndex in range(len(gameOver)): # go through every sample in the batch
            newQValue = reward[sampleIndex] # if the game ended, the target is just the reward
            if not gameOver[sampleIndex]: # if game continues, add the discounted best future value
                newQValue = reward[sampleIndex] + self.discountFactor * torch.max(self.model(nextState[sampleIndex])) # Bellman Equation: r + gamma * max Q(nextState)
            targetQvalues[sampleIndex][torch.argmax(action[sampleIndex]).item()] = newQValue # Put the new target on the action that was actually taken
        # 2. New Q value = reward + discountFactor * max(next predicted q value) -> only if the game is not over
        # target q value = predicted q values.clone()
        # target q values[argmax(action)] = new q value
        self.optimizer.zero_grad() # Clear the gradients left over from the previous step
        loss = self.lossFunction(targetQvalues, predictedQvalues) # How far the predictions are from the target
        loss.backward() # Work out the gradient of the loss for every weight

        self.optimizer.step() # Updates the weight a small step to reduce the loss

