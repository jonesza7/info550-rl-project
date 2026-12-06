'''
Demo: every agent attempting both problems.

Learning agents (tabular Q, Double Q, approximate Q) first train briefly with the boards hidden,
using the same settings as comparisons.py, then play one game with every board printed.
Gridworld games stop at 40 moves. Snake games stop at two apples, death, or 100 moves,
whichever comes first.
'''
import random
from problems import Gridworld, Snake, SinglePlayerGame
from algorithms import RandomAgent, GreedyAgent, TabularQAgent, DoubleQAgent, ApproxQAgent

DELAY = 0.05          # seconds to pause between printed boards
TRAIN_EPSILON = 0.1   # exploration while training (same as comparisons.py)
EVAL_EPSILON = 0.05   # exploration while playing the shown game (same as comparisons.py)


def trainAgent(agent, problem, episodes, cap):
    agent.epsilon = TRAIN_EPSILON
    if hasattr(problem, "randomStart"):
        problem.randomStart = True
    for _ in range(episodes):
        SinglePlayerGame(problem, agent, verbose=False, maxMoves=cap, train=True).playGame()
    if hasattr(problem, "randomStart"):
        problem.randomStart = False
    agent.epsilon = EVAL_EPSILON


def showGame(title, problem, agent, maxMoves, stopAtScore=None):
    print(f"\n=== {title}: {agent} ===")
    SinglePlayerGame(problem, agent, maxMoves=maxMoves, delay=DELAY, stopAtScore=stopAtScore).playGame()


def allAgents(approxAlpha):
    return [RandomAgent(), GreedyAgent(seed=0), TabularQAgent(seed=0), DoubleQAgent(seed=0),
            ApproxQAgent(alpha=approxAlpha, seed=0)]


if __name__ == "__main__":
    random.seed(0)

    for agent in allAgents(approxAlpha=0.1):
        problem = Gridworld(size=10, seed=0)
        if hasattr(agent, "learn"):
            print(f"\nTraining {agent} on Gridworld 10x10 for 1000 games...")
            trainAgent(agent, problem, episodes=1000, cap=200)
        showGame("Gridworld 10x10 (40-move cap)", problem, agent, maxMoves=40)

    for agent in allAgents(approxAlpha=0.003):
        problem = Snake(size=4, seed=0)
        if hasattr(agent, "learn"):
            print(f"\nTraining {agent} on Snake 4x4 for 2000 games...")
            trainAgent(agent, problem, episodes=2000, cap=problem.maxSteps)
        showGame("Snake 4x4 (stops at 2 apples or death)", problem, agent, maxMoves=100, stopAtScore=2)
