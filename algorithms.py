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


class TabularQAgent:
    """Tabular Q-learning (Sutton & Barto, Ch. 6).
    Keeps one value Q(s, a) for every state-move pair it has seen, in a dictionary, starting at 0.
    After each move it updates:
        Q(s, a) <- Q(s, a) + alpha * (reward + gamma * max over a' of Q(s', a') - Q(s, a))
    so Q(s, a) moves toward "reward now plus discounted value of the best next move".
    Moves are chosen epsilon-greedily: a random legal move with probability epsilon, otherwise the
    legal move with the highest Q value, ties broken at random. Because every state has its own entry,
    it can memorize the best move in each state, but it learns nothing about states it never visits."""

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=0.1, seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q = {}

    def __str__(self):
        return "Tabular Q-learning"

    def getQ(self, problem, state, move):
        return self.q.get((state, move), 0.0)

    def bestMove(self, problem, state):
        legal = problem.getLegalMoves(state)
        values = [self.getQ(problem, state, m) for m in legal]
        best = max(values)
        return self.rng.choice([m for m, v in zip(legal, values) if v == best])

    def maxQ(self, problem, state):
        # A finished game has no future reward.
        if problem.isTerminal(state):
            return 0.0
        return max(self.getQ(problem, state, m) for m in problem.getLegalMoves(state))

    def getMove(self, problem):
        state = problem.state
        if self.rng.random() < self.epsilon:
            return self.rng.choice(problem.getLegalMoves(state))
        return self.bestMove(problem, state)

    def learn(self, problem, state, move, reward, nextState):
        target = reward + self.gamma * self.maxQ(problem, nextState)
        old = self.getQ(problem, state, move)
        self.q[(state, move)] = old + self.alpha * (target - old)

