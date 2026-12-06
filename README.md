## Tabular vs. Approximate Q-Learning on Gridworld and Snake

ISTA 450 / INFO 550 course project, Fall 2026. Compares tabular Q-learning, approximate Q-learning with linear features, and Double Q-learning (van Hasselt, 2010) on two one-player games at increasing board sizes, with random and greedy agents as baselines.

- `python demo.py` shows every agent playing both games (about 15 seconds).
- `python comparisons.py` runs every comparison in the report. Set `QUICK = True` at the top for a short test run. Results are saved in `results/`.

The code uses only the Python standard library, NumPy, and matplotlib. OpenCV is imported only by the template's Tic-Tac-Toe display.

---

## Repository Structure

### 1. `algorithms.py`
Contains every agent. Each agent works on both problems through the shared problem interface, so there is one implementation of each algorithm. Each class has comments explaining its update rule.
- `RandomAgent`: picks a random legal move (template code).
- `GreedyAgent`: takes the legal move that lands closest to the goal (Gridworld) or the food (Snake). Baseline added from progress report feedback.
- `TabularQAgent`: tabular Q-learning with an epsilon-greedy policy.
- `DoubleQAgent`: Double Q-learning, the algorithm from outside the course. Keeps two tables; one picks the best next move and the other scores it.
- `ApproxQAgent`: approximate Q-learning with a linear function of the problem's features. Can be limited to a subset of features.

### 2. `comparisons.py`
Runs all comparisons in the report. `compsToRun` selects which ones run, and `QUICK = True` runs a reduced version.
- Comparison 0: random and greedy baselines at every board size.
- Comparison 1: approximate Q-learning feature weights at Gridworld 20x20 and Snake 4x4, ranked by average magnitude and compared to the predictions in `PREDICTED_TOP5`. Low-weight features are dropped only if dropping them does not lower the score.
- Comparison 2: tabular, approximate, and Double Q-learning at every board size with the same training budget over 5 seeds. Reports the first size at which approximate Q-learning takes the lead.

Settings: 1,000 training episodes for Gridworld and 2,000 for Snake; step size 0.1 (approximate Q-learning: 0.1 for Gridworld, 0.003 for Snake); discount 0.99; exploration rate 0.1 while training and 0.05 during evaluation; 20 evaluation games per trained agent. Gridworld training games start on random open cells (exploring starts); evaluation games start at the top-left cell.

### 3. `demo.py`
Each agent plays one printed game of Gridworld 10x10 (40-move cap) and Snake 4x4 (stops at two apples or death). Learning agents train briefly before their game.

### 4. `problems.py`
- `Gridworld`: NxN grid, start top-left, goal bottom-right, 15% of cells blocked by seeded random obstacles, always solvable. Rewards: +1 for reaching the goal, -0.01 per move. Moves into walls and obstacles are not offered.
- `Snake`: NxN board with a length-2 snake starting in the center. Rewards: +10 per apple, -100 for dying, -0.01 per move. Fatal moves are excluded whenever a safe move exists.
- Both problems provide `getFeatures(state, move)` (13 features, all measured relative to the agent's position and scaled from 0 to 1) and `getGoalDistance(state, move)` for the greedy agent.
- `SinglePlayerGame` runs one game. With `train=True`, it calls the agent's `learn` method after every move.
- The template's `Game` and `TicTacToe` are retained.

### 5. `results/`
CSV files and plots written by `comparisons.py`.

---

## Instructions for Students

### Step 0: Prepare Python Environment
These instructions will setup the evaluation environment we will use to evaluate your project. Use this environment (without addition or modification) to make sure your code will run the same on our machines.
- Download and install [Anaconda](https://www.anaconda.com/download)
- Open Terminal (or Anaconda prompt in Windows)
- `conda create --name evalenv python=3.9`
- `conda activate evalenv`
- `pip install --upgrade pip`
- `pip install -r requirements.txt`

### Step 1: Clone the Repository
Click the green "Use this template" button in the upper right, and create your own copy of the repository. Next, clone your new repository to your local machine:  
```
git clone <your_repo>
```
Test your repository/environment:  
- Open Terminal (or Anaconda prompt in Windows)
- `conda activate evalenv`
- Open project directory: `cd <your_directory>`
- `python demo.py`
  
### Step 2: Code Your Project
- Define your problems in [`problems.py`](./problems.py).
- Implement your algorithms in [`algorithms.py`](./algorithms.py).
- Write the comparison logic in [`comparisons.py`](./comparisons.py).
- Create the demonstrations in [`demo.py`](./demo.py).

For detailed instructions, refer to "Course Project Instructions" under "Content" on the D2L page.

### Step 3: Commit Regularly
- Ensure at least 10 commits are made BEFORE the progress report submission deadline.
- Ensure at least 10 commits are made AFTER the progress report submission deadline.
- Make detailed commit messages describing what was added or changed.
