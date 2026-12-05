'''
This file will contain your the code for your problems. 
'''

import numpy as np
import cv2
import time
import random
from collections import deque


moves = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}


def stepCell(cell, move):
   dr, dc = moves[move]
   return (cell[0] + dr, cell[1] + dc)


def manhattan(a, b):
   return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Gridworld:
   """n x n grid where state is agent's cell with row,col"""

   def __init__(self, size=8, obstacleDensity=0.15, seed=0, stepReward=-0.01, goalReward=1.0):
      self.size = size
      self.start = (0, 0)
      self.goal = (size - 1, size - 1)
      self.stepReward = stepReward
      self.goalReward = goalReward
      self.maxSteps = 4 * size * size
      self.obstacles = self.makeObstacles(obstacleDensity, random.Random(seed))
      self.state = self.start
      # Exploring starts: when randomStart is True, reset() puts the agent on a random open cell
      # instead of the start cell. comparisons.py turns this on for training only.
      self.randomStart = False
      self.startRng = random.Random(seed)
      self.openCells = [c for c in self.reachableCells() if c != self.goal]

   def inBounds(self, cell):
      return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size
   
   def isOpen(self, cell):
      return self.inBounds(cell) and cell not in self.obstacles

   def pathExists(self, obstacles):
      seen = {self.start}
      queue = deque([self.start])

      while queue:
         cell = queue.popleft()
         if cell == self.goal:
            return True
         
         for move in moves:
            nxt = stepCell(cell, move)
            if self.inBounds(nxt) and nxt not in obstacles and nxt not in seen:
               seen.add(nxt)
               queue.append(nxt)
      return False
   
   def reachableCells(self):
      """Every open cell the agent can walk to from the start cell (breadth-first search)."""
      seen = {self.start}
      queue = deque([self.start])
      while queue:
         cell = queue.popleft()
         for move in moves:
            nxt = stepCell(cell, move)
            if self.isOpen(nxt) and nxt not in seen:
               seen.add(nxt)
               queue.append(nxt)
      return sorted(seen)

   def makeObstacles(self, density, rng):
      cells = [(r, c) for r in range(self.size) for c in range(self.size)
               if (r, c) not in (self.start, self.goal)]
      cnt = int(density * self.size * self.size)
      while True:
         obstacles = frozenset(rng.sample(cells, cnt))
         if self.pathExists(obstacles):
            return obstacles

   def reset(self):
      if self.randomStart:
         self.state = self.startRng.choice(self.openCells)
      else:
         self.state = self.start
      return self.state
   
   def getLegalMoves(self, state=None):
      if state is None:
         state = self.state
      return [move for move in moves if self.isOpen(stepCell(state, move))]

   def getSuccessor(self, move, state):
      return stepCell(state, move)
   
   def getReward(self, state, nextState):
      if nextState == self.goal:
         return self.goalReward
      return self.stepReward
   
   def isTerminal(self, state=None):
      if state is None:
         state = self.state
      return state == self.goal
   
   def doMove(self, move):
      nextState = self.getSuccessor(move, self.state)
      reward = self.getReward(self.state, nextState)
      self.state = nextState
      return reward
   
   def getScore(self, state=None):
      if state is None:
         state = self.state
      return 1 if state == self.goal else 0

   def showState(self,state=None):
      if state is None:
         state = self.state
      for r in range(self.size):
         row = []
         for c in range(self.size):
            cell= (r,c)
            if cell == state:
               row.append("A")
            elif cell == self.goal:
               row.append("G")
            elif cell in self.obstacles:
               row.append("#")
            else:
               row.append(".")
         print(" ".join(row))
      print()

   def getGoalDistance(self, state, move):
      """Manhattan distance from the cell this move lands on to the goal. Used by the greedy agent."""
      return manhattan(stepCell(state, move), self.goal)

   def getFeatures(self, state, move):
      """Features of taking this move from this state, for approximate Q-learning.
      Every feature describes the cell the move lands on relative to the agent and the goal,
      never the agent's absolute position, so learned weights carry over to any part of the board
      and to any board size. All values fall between 0 and 1."""
      span = self.size - 1
      nxt = stepCell(state, move)
      rowGap = abs(self.goal[0] - nxt[0])
      colGap = abs(self.goal[1] - nxt[1])
      openNbrs = sum(self.isOpen(stepCell(nxt, m)) for m in moves)
      ahead = [stepCell(nxt, move)]
      for _ in range(2):
         ahead.append(stepCell(ahead[-1], move))
      towardGoal = [m for m in moves if manhattan(stepCell(nxt, m), self.goal) < manhattan(nxt, self.goal)]
      return {
         "bias": 1.0,
         "reachesGoal": float(nxt == self.goal),
         "closerToGoal": float(manhattan(nxt, self.goal) < manhattan(state, self.goal)),
         "goalDistance": (rowGap + colGap) / (2 * span),
         "rowGap": rowGap / span,
         "colGap": colGap / span,
         "openNeighbors": openNbrs / 4,
         "deadEnd": float(openNbrs == 1 and nxt != self.goal),
         "blockedAhead": float(not self.isOpen(ahead[0])),
         "obstaclesAhead": sum(not self.isOpen(c) for c in ahead) / 3,
         "onEdge": float(nxt[0] in (0, span) or nxt[1] in (0, span)),
         "alignedWithGoal": float(rowGap == 0 or colGap == 0),
         "towardGoalBlocked": float(nxt != self.goal and
                                    not any(self.isOpen(stepCell(nxt, m)) for m in towardGoal)),
      }

class Snake:
    """n x n Snake; State is like (body, food, alive); body is a tuple of cells and head first."""

    def __init__(self, size=5, seed=0, foodReward=10.0, deathReward=-100.0, stepReward=-0.01):
        self.size = size
        self.foodReward = foodReward
        self.deathReward = deathReward
        self.stepReward = stepReward
        self.maxSteps = 20 * size * size
        self.rng = random.Random(seed)
        self.reset()

    def inBounds(self, cell):
        return 0 <= cell[0] < self.size and 0 <= cell[1] < self.size

    def placeFood(self, body):
        free = [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in body]
        return self.rng.choice(free) if free else None

    def reset(self):
        mid = self.size // 2
        body = ((mid, mid), (mid, mid - 1))
        self.state = (body, self.placeFood(body), True)
        return self.state

    def nextBody(self, body, food, move):
        head = stepCell(body[0], move)
        if head == food:
            return (head,) + body
        return (head,) + body[:-1]

    def isFatal(self, body, food, move):
        head = stepCell(body[0], move)
        if not self.inBounds(head):
            return True
        blocking = set(body) if head == food else set(body[:-1])
        blocking.add(body[1])
        return head in blocking

    def getLegalMoves(self, state=None):
        if state is None:
            state = self.state
        body, food, alive = state
        safe = [move for move in moves if not self.isFatal(body, food, move)]
        return safe if safe else list(moves)

    def getSuccessor(self, move, state):
        body, food, alive = state
        if self.isFatal(body, food, move):
            return (body, food, False)
        newBody = self.nextBody(body, food, move)
        if newBody[0] == food:
            food = self.placeFood(newBody)
        return (newBody, food, True)

    def getReward(self, state, nextState):
        if not nextState[2]:
            return self.deathReward
        if len(nextState[0]) > len(state[0]):
            return self.foodReward
        return self.stepReward

    def isTerminal(self, state=None):
        if state is None:
            state = self.state
        body, food, alive = state
        return not alive or food is None

    def doMove(self, move):
        nextState = self.getSuccessor(move, self.state)
        reward = self.getReward(self.state, nextState)
        self.state = nextState
        return reward

    def getScore(self, state=None):
        if state is None:
            state = self.state
        return len(state[0]) - 2

    def showState(self, state=None):
        if state is None:
            state = self.state
        body, food, alive = state
        for r in range(self.size):
            row = []
            for c in range(self.size):
                cell = (r, c)
                if cell == body[0]:
                    row.append("H" if alive else "X")
                elif cell in body:
                    row.append("o")
                elif cell == food:
                    row.append("*")
                else:
                    row.append(".")
            print(" ".join(row))
        print()

    def getGoalDistance(self, state, move):
        """Manhattan distance from where the head would land to the food. Used by the greedy agent."""
        body, food, alive = state
        return manhattan(stepCell(body[0], move), food)

    def freeSpace(self, body):
        """Number of cells the head can reach without crossing the body (the tail is ignored because it moves)."""
        blocked = set(body[1:-1])
        head = body[0]
        seen = {head}
        queue = deque([head])
        while queue:
            cell = queue.popleft()
            for m in moves:
                nxt = stepCell(cell, m)
                if self.inBounds(nxt) and nxt not in blocked and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return len(seen) - 1

    def getFeatures(self, state, move):
        """Features of taking this move from this state, for approximate Q-learning.
        Every feature is measured from the head's new position, so learned weights carry over
        to any position and board size. All values fall between 0 and 1."""
        body, food, alive = state
        names = ["bias", "fatal", "eatsFood", "closerToFood", "foodDistance", "foodRowGap",
                 "foodColGap", "freeSpace", "openNeighbors", "bodyAdjacent", "onEdge",
                 "tailDistance", "length"]
        if self.isFatal(body, food, move):
            feats = dict.fromkeys(names, 0.0)
            feats["bias"] = 1.0
            feats["fatal"] = 1.0
            return feats
        span = self.size - 1
        cells = self.size * self.size
        newBody = self.nextBody(body, food, move)
        head = newBody[0]
        rest = set(newBody[1:])
        nbrs = [stepCell(head, m) for m in moves]
        return {
            "bias": 1.0,
            "fatal": 0.0,
            "eatsFood": float(head == food),
            "closerToFood": float(manhattan(head, food) < manhattan(body[0], food)),
            "foodDistance": manhattan(head, food) / (2 * span),
            "foodRowGap": abs(food[0] - head[0]) / span,
            "foodColGap": abs(food[1] - head[1]) / span,
            "freeSpace": self.freeSpace(newBody) / cells,
            "openNeighbors": sum(self.inBounds(c) and c not in rest for c in nbrs) / 4,
            "bodyAdjacent": sum(c in rest for c in nbrs) / 4,
            "onEdge": float(head[0] in (0, span) or head[1] in (0, span)),
            "tailDistance": manhattan(head, newBody[-1]) / (2 * span),
            "length": len(newBody) / cells,
        }

class Game:
    def __init__(self, problem, pZero, pOne,verbose=True):
      self.problem = problem      
      self.players = [pZero,pOne]   
      self.verbose = verbose   
      if self.verbose:
         self.problem.showState()               
    def playGame(self):
      pCur=0
      while self.problem.isTerminal()==False:
         move = self.players[pCur].getMove(self.problem)           
         self.problem.doMove(move)
         if self.verbose:
            self.problem.showState()
            print(f"Move {self.problem.ticks}:")
            print(self.problem.state)
         pCur = np.abs(pCur-1)
        
      wIndex = self.problem.getWinner()
      winner = self.players[wIndex]
      if wIndex == -1:
         winner = "DRAW"
      #display final state
      print(f"The Winner is {winner} ({wIndex})!")
      if self.verbose:
         self.problem.showState(4000)
      return wIndex

class SinglePlayerGame:
   "Runs one game of a 1 player problem (gridworld or snake)"

   def __init__(self, problem, player, verbose=True, maxMoves=None, delay=0.0, stopAtScore=None, train=False):
      self.problem = problem
      self.player = player
      self.verbose = verbose
      self.maxMoves = maxMoves if maxMoves is not None else problem.maxSteps
      self.delay = delay
      self.stopAtScore = stopAtScore
      self.train = train

   def playGame(self):
      self.problem.reset()
      totalReward = 0.0
      moves = 0
      if self.verbose:
         self.problem.showState()
      while not self.problem.isTerminal() and moves < self.maxMoves:
         if self.stopAtScore is not None and self.problem.getScore() >= self.stopAtScore:
            break
         state = self.problem.state
         move = self.player.getMove(self.problem)
         reward = self.problem.doMove(move)
         totalReward += reward
         if self.train:
            self.player.learn(self.problem, state, move, reward, self.problem.state)
         moves += 1
         if self.verbose:
            print(f"Move {moves}: {move}")
            self.problem.showState()
            time.sleep(self.delay)
      score = self.problem.getScore()
      if self.verbose:
         print(f"{self.player} finished after {moves} moves. Score {score}, total reward: {totalReward:.2f}")
      return score, totalReward, moves



class TicTacToe:
   def __init__(self):
      self.state = np.zeros((3,3))      
      self.ticks=-1      
   def getLegalMoves(self, state=None):
      if state is None:
         state = self.state
      moves = []
      mark = 1
      if np.sum(np.abs(state))%2!=0:
         mark = -1       
      for i in range(state.shape[0]):
         for j in range(state.shape[1]):
            if state[i,j]==0:
               moves.append((mark,(i,j)))
      return moves             
   def getSuccessor(self, move, state):
      mark = move[0]
      loc = move[1]
      state[loc] = mark
      return state
   def doMove(self,move):
      self.state = self.getSuccessor(move,self.state)
      self.ticks+=1
   def isTerminal(self, state=None):
      if state is None:
         state = self.state         
      terminal = False
      val = self.evalTerminal(state)      
      if val ==0 and np.sum(np.abs(state))==9:
         terminal = True
      if val!=0:
         terminal = True
      return terminal
   def evalTerminal(self, state=None):
      if state is None:
         state = self.state
      val = 0      
      
      pZeroWins = [np.max(np.sum(state,0))==3,np.max(np.sum(state,1))==3,np.trace(state)==3,np.trace(state[:,::-1])==3]
      pOneWins = [np.min(np.sum(state,0))==-3,np.min(np.sum(state,1))==-3,np.trace(state)==-3,np.trace(state[:,::-1])==-3]

      if np.any(pZeroWins):
         val = 1
      if np.any(pOneWins):
         val = -1
      return val
   def getWinner(self, state=None):
      if state is None:
         state = self.state
      val = self.evalTerminal(state)
      if val==1:
         return 0 
      elif val==-1:
         return 1
      else:
         return -1
   def showState(self, ms = 1000,state=None):
      if state is None:
         state = self.state  

      screen = np.zeros((150,150)).astype(np.uint8)         
      screen = cv2.line(screen,(0,49),(149,49),255) 
      screen = cv2.line(screen,(0,99),(149,99),255)
      screen = cv2.line(screen,(49,0),(49,149),255) 
      screen = cv2.line(screen,(99,0),(99,149),255)

      for i in range(state.shape[0]):
         for j in range(state.shape[1]):
            if state[i,j]==1:
               screen = cv2.line(screen,(5 +j*50,5+i*50),(44+j*50,44+i*50),255,2,cv2.LINE_AA) 
               screen = cv2.line(screen,(44+j*50,5+i*50),(5 +j*50,44+i*50),255,2,cv2.LINE_AA) 
            if state[i,j]==-1:
               screen = cv2.circle(screen, (25 +j*50,25+i*50), 20, 255, 2,cv2.LINE_AA) 
               
      cv2.imshow('TicTacToe',screen)
      cv2.waitKey(ms)
