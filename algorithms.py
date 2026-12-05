'''
This file contains the agents. Every agent works on every problem in problems.py through the shared
interface (getLegalMoves, getSuccessor, doMove, isTerminal, plus getGoalDistance for the greedy agent
and getFeatures for approximate Q-learning), so there is one implementation of each algorithm.

Learning agents also have learn(problem, state, move, reward, nextState), which SinglePlayerGame calls
after every move when train=True. Their epsilon attribute controls exploration; comparisons.py lowers it
during training and sets it to 0 for evaluation.
'''
import random

class RandomAgent:
  def __str__(self):
    return "Random Agent"
  def getMove(self, problem):
    moves = problem.getLegalMoves()
    return moves[random.randrange(len(moves))]


class GreedyAgent:
    """Baseline from instructor feedback. Takes the legal move that lands closest to the goal
    (the goal cell in Gridworld, the food in Snake), breaking ties at random. It looks one move ahead
    and never learns. Immediately lethal moves are already removed by getLegalMoves whenever a safe
    move exists, so the greedy agent only avoids those."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def __str__(self):
        return "Greedy Agent"

    def getMove(self, problem):
        state = problem.state
        legal = problem.getLegalMoves(state)
        dists = [problem.getGoalDistance(state, m) for m in legal]
        best = min(dists)
        return self.rng.choice([m for m, d in zip(legal, dists) if d == best])

