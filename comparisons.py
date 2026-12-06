'''
This file runs every comparison in the report:  python comparisons.py

compsToRun picks which comparisons run (all three by default):
  0  Baselines: random and greedy agents on every game and size. No training.
  1  Feature weights: trains approximate Q-learning with every feature, ranks the features by average
     weight magnitude, compares that ranking to PREDICTED_TOP5, and tries dropping features whose
     average magnitude is below PRUNE_FRACTION of the largest one. Comparison 2 uses the smaller
     feature set only if it scores at least as well as the full set; otherwise it keeps every feature.
     (If comparison 1 is skipped, comparison 2 uses every feature.)
  2  Main comparison: tabular Q-learning, approximate Q-learning, and Double Q-learning at every board
     size with the same training budget, over several seeds. Reports the first size at which
     approximate Q-learning takes the lead over tabular Q-learning.

Set QUICK = True to run a small version (fewer sizes, seeds, and episodes) as a test.
Results print to the terminal and are saved in results/ as CSV files and PNG plots.
'''
import os
import csv
import time
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save plots to files without opening windows
import matplotlib.pyplot as plt
import problems as prb
import algorithms as alg

compsToRun = [0, 1, 2]
QUICK = False

# Fill these in BEFORE running comparison 1: the five features you expect to get the largest weights.
PREDICTED_TOP5 = {
    "Gridworld": ["closerToGoal", "goalDistance", "openNeighbors", "towardGoalBlocked", "alignedWithGoal"],
    "Snake": ["fatal", "closerToFood", "eatsFood", "openNeighbors", "foodDistance"],
}

GAMES = {
    "Gridworld": {
        "make": lambda size, seed: prb.Gridworld(size=size, seed=seed),
        "sizes": [5, 10, 15, 20, 30, 40],
        "quickSizes": [5, 10, 20],
        "trainEpisodes": 1000,
        "moveCap": lambda problem: 20 * problem.size,  # about 10 times the shortest route
        "featureSize": 20,                               # board size used for comparison 1
        "approxAlpha": 0.1,
    },
    "Snake": {
        "make": lambda size, seed: prb.Snake(size=size, seed=seed),
        "sizes": [3, 4, 5],
        "quickSizes": [3, 4],
        "trainEpisodes": 2000,
        "moveCap": lambda problem: problem.maxSteps,
        "featureSize": 4,
        "approxAlpha": 0.003,  # smaller step size because Snake's rewards (+10, -100) are large
    },
}

SEEDS = 5             # independent runs per condition; each seed gives a different board or food sequence
EVAL_EPISODES = 20    # evaluation games per trained agent
ALPHA = 0.1           # step size for tabular and Double Q-learning
GAMMA = 0.99          # discount factor for every learning agent
TRAIN_EPSILON = 0.1   # exploration rate while training
EVAL_EPSILON = 0.05   # small exploration during evaluation so no agent gets stuck repeating two moves forever
PRUNE_FRACTION = 0.05 # comparison 1 drops features whose average |weight| is below 5% of the largest

if QUICK:
    SEEDS = 2
    EVAL_EPISODES = 5
    for settings in GAMES.values():
        settings["sizes"] = settings["quickSizes"]
        settings["trainEpisodes"] //= 5

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
LEARNERS = ["Tabular Q", "Approximate Q", "Double Q"]
STYLES = {  # marker and line style differ for every agent so the plots read without color
    "Tabular Q": dict(marker="o", linestyle="-"),
    "Approximate Q": dict(marker="s", linestyle="--"),
    "Double Q": dict(marker="^", linestyle="-."),
    "Random": dict(marker="x", linestyle=":"),
    "Greedy": dict(marker="D", linestyle=":"),
}


def makeAgent(name, game, seed, featureNames=None):
    if name == "Random":
        random.seed(seed)  # RandomAgent uses Python's shared random generator
        return alg.RandomAgent()
    if name == "Greedy":
        return alg.GreedyAgent(seed=seed)
    if name == "Tabular Q":
        return alg.TabularQAgent(alpha=ALPHA, gamma=GAMMA, seed=seed)
    if name == "Double Q":
        return alg.DoubleQAgent(alpha=ALPHA, gamma=GAMMA, seed=seed)
    if name == "Approximate Q":
        return alg.ApproxQAgent(alpha=GAMES[game]["approxAlpha"], gamma=GAMMA, seed=seed,
                                featureNames=featureNames)
    raise ValueError(name)


def train(agent, problem, episodes, cap):
    """Plays training games with exploration and learning on. Gridworld training games start on random
    open cells (exploring starts) so every agent sees the whole board; evaluation games always start
    at the top-left cell."""
    agent.epsilon = TRAIN_EPSILON
    if hasattr(problem, "randomStart"):
        problem.randomStart = True
    for _ in range(episodes):
        prb.SinglePlayerGame(problem, agent, verbose=False, maxMoves=cap, train=True).playGame()
    if hasattr(problem, "randomStart"):
        problem.randomStart = False


def evaluate(agent, problem, episodes, cap):
    """Plays games with learning off. Returns average score, average reward, and average moves."""
    if hasattr(agent, "epsilon"):
        agent.epsilon = EVAL_EPSILON
    totals = [0.0, 0.0, 0.0]
    for _ in range(episodes):
        result = prb.SinglePlayerGame(problem, agent, verbose=False, maxMoves=cap).playGame()
        for i in range(3):
            totals[i] += result[i]
    return [t / episodes for t in totals]


def parameterCount(agent):
    """Table entries for tabular agents, weights for approximate Q-learning."""
    if isinstance(agent, alg.ApproxQAgent):
        return len(agent.weights)
    if isinstance(agent, alg.DoubleQAgent):
        return len(agent.qa) + len(agent.qb)
    return len(agent.q)


def saveCsv(name, header, rows):
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved {path}")


def summarize(rows, keyCols, valueCol):
    """Groups rows by the key columns and returns {key: (mean, standard deviation)} of one column."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[c] for c in keyCols), []).append(row[valueCol])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in groups.items()}


# ---------------------------------------------------------------------------------------------
# Comparison 0: random and greedy baselines
# ---------------------------------------------------------------------------------------------
baselineScores = {}
if 0 in compsToRun:
    print("\n=== Comparison 0: random and greedy baselines ===")
    rows = []
    for game, settings in GAMES.items():
        for size in settings["sizes"]:
            for name in ["Random", "Greedy"]:
                for seed in range(SEEDS):
                    problem = settings["make"](size, seed)
                    agent = makeAgent(name, game, seed)
                    score, reward, moves = evaluate(agent, problem, EVAL_EPISODES, settings["moveCap"](problem))
                    rows.append([game, size, name, seed, score, reward, moves])
    saveCsv("baselines.csv", ["game", "size", "agent", "seed", "score", "reward", "moves"], rows)
    scores = summarize(rows, [0, 1, 2], 4)
    rewards = summarize(rows, [0, 1, 2], 5)
    print(f"{'game':10} {'size':>4}  {'agent':8} {'score':>14} {'reward':>9}")
    for (game, size, name), (m, sd) in scores.items():
        print(f"{game:10} {size:4d}  {name:8} {m:7.2f} ± {sd:4.2f} {rewards[(game, size, name)][0]:9.2f}")
        baselineScores[(game, size, name)] = m


# ---------------------------------------------------------------------------------------------
# Comparison 1: feature weights and pruning
# ---------------------------------------------------------------------------------------------
keptFeatures = {}
if 1 in compsToRun:
    print("\n=== Comparison 1: approximate Q-learning feature weights ===")
    for game, settings in GAMES.items():
        size = settings["featureSize"]
        weightRuns, fullScores = [], []
        for seed in range(SEEDS):
            problem = settings["make"](size, seed)
            cap = settings["moveCap"](problem)
            agent = makeAgent("Approximate Q", game, seed)
            train(agent, problem, settings["trainEpisodes"], cap)
            weightRuns.append(dict(agent.weights))
            fullScores.append(evaluate(agent, problem, EVAL_EPISODES, cap)[0])
        names = sorted(weightRuns[0])
        meanAbs = {f: float(np.mean([abs(w[f]) for w in weightRuns])) for f in names}
        meanSigned = {f: float(np.mean([w[f] for w in weightRuns])) for f in names}
        ranked = sorted(names, key=lambda f: -meanAbs[f])
        largest = max(meanAbs[f] for f in names if f != "bias")
        kept = [f for f in ranked if f == "bias" or meanAbs[f] >= PRUNE_FRACTION * largest]

        print(f"\n{game} {size}x{size}, {SEEDS} seeds, {settings['trainEpisodes']} training episodes")
        print(f"{'rank':>4}  {'feature':18} {'mean |w|':>9} {'mean w':>9}  kept")
        for i, f in enumerate(ranked, 1):
            print(f"{i:4d}  {f:18} {meanAbs[f]:9.3f} {meanSigned[f]:9.3f}  {'yes' if f in kept else 'DROPPED'}")
        saveCsv(f"feature_weights_{game.lower()}.csv", ["rank", "feature", "mean_abs_weight", "mean_weight", "kept"],
                [[i, f, meanAbs[f], meanSigned[f], f in kept] for i, f in enumerate(ranked, 1)])

        predicted = PREDICTED_TOP5.get(game, [])
        if predicted:
            actualTop = [f for f in ranked if f != "bias"][:5]
            hits = [f for f in predicted if f in actualTop]
            print(f"Predicted top 5: {predicted}")
            print(f"Actual top 5 (excluding bias): {actualTop}")
            print(f"{len(hits)} of 5 predictions in the actual top 5: {hits}")

        prunedScores = []
        for seed in range(SEEDS):
            problem = settings["make"](size, seed)
            cap = settings["moveCap"](problem)
            agent = makeAgent("Approximate Q", game, seed, featureNames=kept)
            train(agent, problem, settings["trainEpisodes"], cap)
            prunedScores.append(evaluate(agent, problem, EVAL_EPISODES, cap)[0])
        print(f"Average score with all {len(names)} features: {np.mean(fullScores):.2f} ± {np.std(fullScores):.2f}")
        print(f"Average score with the {len(kept)} kept features: {np.mean(prunedScores):.2f} ± {np.std(prunedScores):.2f}")
        if np.mean(prunedScores) >= np.mean(fullScores):
            keptFeatures[game] = kept
            print(f"Comparison 2 will use the {len(kept)} kept features.")
        else:
            keptFeatures[game] = None
            print(f"Dropping features lowered the score, so comparison 2 will use all {len(names)} features.")

        fig, ax = plt.subplots(figsize=(7, 5))
        y = np.arange(len(ranked))[::-1]
        bars = ax.barh(y, [meanAbs[f] for f in ranked], color="0.6", edgecolor="black")
        for bar, f in zip(bars, ranked):
            if f not in kept:
                bar.set_hatch("//")
                bar.set_color("white")
                bar.set_edgecolor("black")
        ax.set_yticks(y)
        ax.set_yticklabels([f + ("" if f in kept else "  (dropped)") for f in ranked])
        ax.set_xlabel("Average |weight| across seeds")
        ax.set_title(f"{game} {size}x{size}: approximate Q-learning feature weights")
        fig.tight_layout()
        path = os.path.join(RESULTS_DIR, f"feature_weights_{game.lower()}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


# ---------------------------------------------------------------------------------------------
# Comparison 2: tabular vs approximate vs Double Q-learning across board sizes
# ---------------------------------------------------------------------------------------------
if 2 in compsToRun:
    print("\n=== Comparison 2: learning agents across board sizes ===")
    rows = []
    for game, settings in GAMES.items():
        features = keptFeatures.get(game)  # None means every feature
        for size in settings["sizes"]:
            for name in LEARNERS:
                for seed in range(SEEDS):
                    problem = settings["make"](size, seed)
                    cap = settings["moveCap"](problem)
                    agent = makeAgent(name, game, seed, featureNames=features)
                    start = time.time()
                    train(agent, problem, settings["trainEpisodes"], cap)
                    seconds = time.time() - start
                    score, reward, moves = evaluate(agent, problem, EVAL_EPISODES, cap)
                    rows.append([game, size, name, seed, score, reward, moves, parameterCount(agent), seconds])
                print(f"  finished {game} {size}x{size} {name}", flush=True)
    saveCsv("main_comparison.csv",
            ["game", "size", "agent", "seed", "score", "reward", "moves", "parameters", "train_seconds"], rows)

    scores = summarize(rows, [0, 1, 2], 4)
    rewards = summarize(rows, [0, 1, 2], 5)
    params = summarize(rows, [0, 1, 2], 7)
    summaryRows = []
    for game, settings in GAMES.items():
        print(f"\n{game}: average evaluation score (± standard deviation over {SEEDS} seeds) "
              f"after {settings['trainEpisodes']} training episodes")
        print(f"{'size':>4}  " + "  ".join(f"{name:>16}" for name in LEARNERS) + "   leader")
        crossover = None
        for size in settings["sizes"]:
            cells = []
            for name in LEARNERS:
                m, sd = scores[(game, size, name)]
                cells.append(f"{m:8.2f} ± {sd:5.2f}")
                summaryRows.append([game, size, name, m, sd, rewards[(game, size, name)][0],
                                    params[(game, size, name)][0]])
            tab = scores[(game, size, "Tabular Q")][0]
            apx = scores[(game, size, "Approximate Q")][0]
            leader = "approximate" if apx > tab else ("tabular" if tab > apx else "tie")
            if crossover is None and apx > tab:
                crossover = size
            print(f"{size:4d}  " + "  ".join(f"{c:>16}" for c in cells) + f"   {leader}")
        if crossover is None:
            print(f"Approximate Q-learning never took the lead on {game} at these sizes.")
        else:
            print(f"Approximate Q-learning first takes the lead on {game} at {crossover}x{crossover}.")
        for size in settings["sizes"]:
            diff = scores[(game, size, "Double Q")][0] - scores[(game, size, "Tabular Q")][0]
            print(f"  Double Q minus tabular Q at {size}x{size}: {diff:+.2f}")

        fig, ax = plt.subplots(figsize=(7, 5))
        sizes = settings["sizes"]
        for name in LEARNERS:
            means = [scores[(game, s, name)][0] for s in sizes]
            sds = [scores[(game, s, name)][1] for s in sizes]
            ax.errorbar(sizes, means, yerr=sds, capsize=4, label=name, color="black", **STYLES[name])
        for name in ["Random", "Greedy"]:
            if (game, sizes[0], name) in baselineScores:
                ax.plot(sizes, [baselineScores[(game, s, name)] for s in sizes], label=f"{name} (baseline)",
                        color="0.5", **STYLES[name])
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s}x{s}" for s in sizes])
        ax.set_xlabel("Board size")
        ax.set_ylabel("Goal reached (fraction of games)" if game == "Gridworld" else "Apples eaten per game")
        ax.set_title(f"{game}: {settings['trainEpisodes']} training episodes, {SEEDS} seeds")
        ax.legend()
        fig.tight_layout()
        path = os.path.join(RESULTS_DIR, f"main_{game.lower()}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")
    saveCsv("main_summary.csv", ["game", "size", "agent", "mean_score", "sd_score", "mean_reward", "mean_parameters"],
            summaryRows)
