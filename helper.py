import matplotlib.pyplot as plt # Matplotlib: draw the live training chart
from IPython import display # refresh the chart when running inside a notebook

plt.ion() # Interactive Mode: the chart window updates without blocking the program

def plot(scores, meanScore): # Redraw the chart of each games score and the running average score
    display.clear_output(wait = True) # Clear the previous output (only matters in a notebook)
    display.display(plt.gcf()) # Show the current figure (only matters in a notebook)
    plt.clf() # Clear the figure so it can be redrawn again from scratch
    plt.title("Training...") # Chart title 
    plt.xlabel("Number of Games") # Label for the x axis
    plt.ylabel("Score") # Label for the Y axis
    plt.plot(scores) # Line of the score of every game
    plt.plot(meanScore) # Line of the average score so far
    plt.ylim(ymin=0) # Start the y axis at 0
    plt.text(len(scores)-1, scores[-1], str[scores[-1]]) # write the latest score next to the end of its line
    plt.text(len(meanScore) - 1, meanScore[-1], str[meanScore-1]) # write the latest average score next to the end of its line
    plt.show(block=False) # Show the window without pausing the program
    plt.pause(.1) # Pause 0.1 seconds so the window has time to redraw