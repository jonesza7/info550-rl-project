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


class DoubleQAgent(TabularQAgent):
    """Double Q-learning (van Hasselt, NeurIPS 2010). The algorithm from outside the course.
    Standard Q-learning uses the same table both to pick the best next move and to score it. Any move
    whose value happens to be overestimated gets picked and its inflated value gets copied backward,
    so values drift upward (overestimation bias). Double Q-learning keeps two tables, A and B. On each
    update it flips a coin to choose which table to update, picks the best next move using that table,
    and scores that move using the other table:
        A(s, a) <- A(s, a) + alpha * (reward + gamma * B(s', argmax over a' of A(s', a')) - A(s, a))
    and the same with A and B swapped. Moves are chosen using A + B. Everything else matches
    tabular Q-learning, so any difference in results comes from the two-table update."""

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=0.1, seed=None):
        super().__init__(alpha, gamma, epsilon, seed)
        self.qa = {}
        self.qb = {}

    def __str__(self):
        return "Double Q-learning"

    def getQ(self, problem, state, move):
        key = (state, move)
        return self.qa.get(key, 0.0) + self.qb.get(key, 0.0)

    def learn(self, problem, state, move, reward, nextState):
        if self.rng.random() < 0.5:
            update, other = self.qa, self.qb
        else:
            update, other = self.qb, self.qa
        if problem.isTerminal(nextState):
            target = reward
        else:
            legal = problem.getLegalMoves(nextState)
            values = [update.get((nextState, m), 0.0) for m in legal]
            best = max(values)
            bestNext = self.rng.choice([m for m, v in zip(legal, values) if v == best])
            target = reward + self.gamma * other.get((nextState, bestNext), 0.0)
        key = (state, move)
        old = update.get(key, 0.0)
        update[key] = old + self.alpha * (target - old)


class ApproxQAgent(TabularQAgent):
    """Approximate Q-learning with linear features (Russell & Norvig, Section 21.4).
    Instead of a table, Q(s, a) is a weighted sum of the problem's features:
        Q(s, a) = sum over i of w_i * f_i(s, a)
    After each move, every weight moves in proportion to its feature's value:
        w_i <- w_i + alpha * (reward + gamma * max over a' of Q(s', a') - Q(s, a)) * f_i(s, a)
    States with similar features share the same weights, so what it learns in one place applies
    everywhere, including states it has never visited. The cost is that it cannot memorize the best
    move for one particular state. featureNames limits which of the problem's features are used
    (None means all of them). The learned weights are in self.weights."""

    def __init__(self, alpha=0.01, gamma=0.99, epsilon=0.1, seed=None, featureNames=None):
        super().__init__(alpha, gamma, epsilon, seed)
        self.featureNames = featureNames
        self.weights = {}
        # Features depend only on (state, move), so they are cached to avoid recomputing them.
        # The cache is cleared when it gets large, which only happens on Snake's huge state space.
        self.cache = {}

    def __str__(self):
        return "Approximate Q-learning"

    def features(self, problem, state, move):
        key = (state, move)
        feats = self.cache.get(key)
        if feats is None:
            feats = problem.getFeatures(state, move)
            if self.featureNames is not None:
                feats = {f: feats[f] for f in self.featureNames}
            if len(self.cache) > 200000:
                self.cache.clear()
            self.cache[key] = feats
        return feats

    def getQ(self, problem, state, move):
        return sum(self.weights.get(f, 0.0) * v for f, v in self.features(problem, state, move).items())

    def learn(self, problem, state, move, reward, nextState):
        target = reward + self.gamma * self.maxQ(problem, nextState)
        feats = self.features(problem, state, move)
        diff = target - sum(self.weights.get(f, 0.0) * v for f, v in feats.items())
        for f, v in feats.items():
            self.weights[f] = self.weights.get(f, 0.0) + self.alpha * diff * v
