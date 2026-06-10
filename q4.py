
from collections import deque
import heapq, math, random
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — UNINFORMED SEARCH
# ─────────────────────────────────────────────────────────────────────────────

# Sample graph (adjacency list) used by all search algorithms
graph = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F'],
    'D': [],
    'E': ['G'],
    'F': [],
    'G': []
}

# ── 1.1 BFS ──────────────────────────────────────────────────────────────────
def bfs(graph, start, goal):
    """Breadth-First Search — explores level by level (uses a queue)."""
    queue   = deque([[start]])          # each item is the full path so far
    visited = set()

    while queue:
        path = queue.popleft()
        node = path[-1]

        if node == goal:
            return path

        if node not in visited:
            visited.add(node)
            for neighbor in graph.get(node, []):
                queue.append(path + [neighbor])

    return None  # no path found

# ── 1.2 DFS ──────────────────────────────────────────────────────────────────
def dfs(graph, start, goal, visited=None, path=None):
    """Depth-First Search — explores as deep as possible (recursive)."""
    if visited is None: visited = set()
    if path    is None: path    = [start]

    visited.add(start)

    if start == goal:
        return path

    for neighbor in graph.get(start, []):
        if neighbor not in visited:
            result = dfs(graph, neighbor, goal, visited, path + [neighbor])
            if result:
                return result

    return None

# ── 1.3 UCS ──────────────────────────────────────────────────────────────────
# Weighted graph for UCS
weighted_graph = {
    'A': [('B', 1), ('C', 4)],
    'B': [('D', 2), ('E', 5)],
    'C': [('F', 1)],
    'D': [],
    'E': [('G', 1)],
    'F': [],
    'G': []
}

def ucs(graph, start, goal):
    """Uniform Cost Search — expands lowest cumulative cost node first."""
    # heap stores (cost, path)
    heap    = [(0, [start])]
    visited = {}

    while heap:
        cost, path = heapq.heappop(heap)
        node       = path[-1]

        if node == goal:
            return path, cost

        if node in visited and visited[node] <= cost:
            continue
        visited[node] = cost

        for neighbor, edge_cost in graph.get(node, []):
            heapq.heappush(heap, (cost + edge_cost, path + [neighbor]))

    return None, float('inf')

# ── 1.4 IDS (Iterative Deepening Search) ─────────────────────────────────────
def dls(graph, node, goal, limit, path, visited):
    """Depth-Limited Search — helper for IDS."""
    if node == goal:
        return path
    if limit == 0:
        return None

    visited.add(node)
    for neighbor in graph.get(node, []):
        if neighbor not in visited:
            result = dls(graph, neighbor, goal, limit - 1,
                         path + [neighbor], visited.copy())
            if result:
                return result
    return None

def ids(graph, start, goal, max_depth=10):
    """Iterative Deepening Search — combines DFS memory efficiency + BFS completeness."""
    for depth in range(max_depth + 1):
        result = dls(graph, start, goal, depth, [start], set())
        if result:
            return result, depth
    return None, -1

# ── 1.5 LDS (Limited Depth Search) ──────────────────────────────────────────
def lds(graph, start, goal, limit):
    """Limited Depth Search — DFS that stops at a fixed depth limit."""
    return dls(graph, start, goal, limit, [start], set())

# ── 1.6 Bidirectional BFS ────────────────────────────────────────────────────
def bidirectional_bfs(graph, start, goal):
    """Bidirectional BFS — searches from both ends; meets in the middle."""
    if start == goal:
        return [start]

    # forward and backward frontiers
    front_visited = {start: [start]}
    back_visited  = {goal:  [goal]}
    front_queue   = deque([start])
    back_queue    = deque([goal])

    # build reverse graph
    reverse = {n: [] for n in graph}
    for node, neighbors in graph.items():
        for nb in neighbors:
            reverse[nb].append(node)

    while front_queue or back_queue:
        # expand forward
        if front_queue:
            node = front_queue.popleft()
            for nb in graph.get(node, []):
                if nb not in front_visited:
                    front_visited[nb] = front_visited[node] + [nb]
                    front_queue.append(nb)
                if nb in back_visited:            # meeting point found
                    return front_visited[nb] + back_visited[nb][::-1][1:]

        # expand backward
        if back_queue:
            node = back_queue.popleft()
            for nb in reverse.get(node, []):
                if nb not in back_visited:
                    back_visited[nb] = back_visited[node] + [nb]
                    back_queue.append(nb)
                if nb in front_visited:
                    return front_visited[nb] + back_visited[nb][::-1][1:]

    return None


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — INFORMED SEARCH
# ─────────────────────────────────────────────────────────────────────────────

# Heuristic table (estimated cost to goal 'G')
heuristic = {'A': 6, 'B': 4, 'C': 5, 'D': 2, 'E': 1, 'F': 3, 'G': 0}

# ── 2.1 Greedy Best-First Search ─────────────────────────────────────────────
def greedy_bfs(graph, start, goal, h):
    """Greedy Best-First Search — always expands node with lowest h(n)."""
    heap    = [(h[start], [start])]
    visited = set()

    while heap:
        _, path = heapq.heappop(heap)
        node    = path[-1]

        if node == goal:
            return path

        if node not in visited:
            visited.add(node)
            for neighbor, _ in graph.get(node, []):
                if neighbor not in visited:
                    heapq.heappush(heap, (h[neighbor], path + [neighbor]))

    return None

# ── 2.2 A* Search ────────────────────────────────────────────────────────────
def a_star(graph, start, goal, h):
    """A* Search — expands node with lowest f(n) = g(n) + h(n)."""
    # heap stores (f, g, path)
    heap    = [(h[start], 0, [start])]
    visited = {}

    while heap:
        f, g, path = heapq.heappop(heap)
        node       = path[-1]

        if node == goal:
            return path, g

        if node in visited and visited[node] <= g:
            continue
        visited[node] = g

        for neighbor, cost in graph.get(node, []):
            new_g = g + cost
            new_f = new_g + h[neighbor]
            heapq.heappush(heap, (new_f, new_g, path + [neighbor]))

    return None, float('inf')


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — GENETIC ALGORITHM
# ─────────────────────────────────────────────────────────────────────────────

def genetic_algorithm(target="HELLO", pop_size=100, generations=500, mutation_rate=0.01):
    """
    GA to evolve a string matching `target`.
    Fitness = number of characters matching the target.
    """
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "

    def random_individual():
        return [random.choice(chars) for _ in range(len(target))]

    def fitness(individual):
        return sum(1 for a, b in zip(individual, target) if a == b)

    def crossover(p1, p2):
        pt = random.randint(1, len(target) - 1)
        return p1[:pt] + p2[pt:]

    def mutate(individual):
        return [random.choice(chars) if random.random() < mutation_rate else c
                for c in individual]

    # initial population
    population = [random_individual() for _ in range(pop_size)]

    for gen in range(generations):
        # sort by fitness descending
        population.sort(key=fitness, reverse=True)

        if fitness(population[0]) == len(target):
            print(f"GA solved at generation {gen}: {''.join(population[0])}")
            return population[0]

        # keep top 20%, breed the rest
        survivors = population[:pop_size // 5]
        children  = []
        while len(children) < pop_size - len(survivors):
            p1, p2 = random.choices(survivors, k=2)
            children.append(mutate(crossover(p1, p2)))

        population = survivors + children

    best = population[0]
    print(f"GA best after {generations} gens: {''.join(best)}  fitness={fitness(best)}")
    return best


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — PARTICLE SWARM OPTIMIZATION (PSO)
# ─────────────────────────────────────────────────────────────────────────────

def pso(objective, dim=2, n_particles=30, iterations=100,
        w=0.5, c1=1.5, c2=1.5, bounds=(-5, 5)):
    """
    PSO minimises `objective(x)` in `dim` dimensions.
    w  = inertia weight
    c1 = cognitive coefficient (personal best)
    c2 = social coefficient    (global best)
    """
    lo, hi = bounds

    # initialise particles randomly
    pos = np.random.uniform(lo, hi, (n_particles, dim))
    vel = np.random.uniform(-1, 1,  (n_particles, dim))

    pbest     = pos.copy()                          # personal best positions
    pbest_val = np.array([objective(p) for p in pos])

    gbest_idx = np.argmin(pbest_val)
    gbest     = pbest[gbest_idx].copy()             # global best position
    gbest_val = pbest_val[gbest_idx]

    for _ in range(iterations):
        r1, r2 = np.random.rand(n_particles, dim), np.random.rand(n_particles, dim)

        # update velocity and position
        vel = (w * vel
               + c1 * r1 * (pbest - pos)
               + c2 * r2 * (gbest  - pos))
        pos = np.clip(pos + vel, lo, hi)

        # evaluate and update bests
        vals = np.array([objective(p) for p in pos])
        improved = vals < pbest_val
        pbest[improved]     = pos[improved]
        pbest_val[improved] = vals[improved]

        if vals.min() < gbest_val:
            gbest_val = vals.min()
            gbest     = pos[np.argmin(vals)].copy()

    print(f"PSO best value: {gbest_val:.6f}  at {gbest}")
    return gbest, gbest_val

# Example objective: Sphere function  f(x) = sum(x_i^2),  minimum = 0
# pso(lambda x: sum(xi**2 for xi in x))


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — ANT COLONY OPTIMIZATION (ACO) — TSP
# ─────────────────────────────────────────────────────────────────────────────

def aco_tsp(dist_matrix, n_ants=10, iterations=100,
            alpha=1.0, beta=2.0, rho=0.5, Q=100):
    """
    ACO solves TSP given a square distance matrix.
    alpha = pheromone importance
    beta  = heuristic (1/dist) importance
    rho   = evaporation rate
    Q     = pheromone deposit constant
    """
    n     = len(dist_matrix)
    pheromone = np.ones((n, n))              # initialise all pheromone = 1

    best_tour, best_len = None, float('inf')

    for _ in range(iterations):
        all_tours, all_lens = [], []

        for _ in range(n_ants):
            tour     = [random.randint(0, n - 1)]   # random start city
            unvisited = set(range(n)) - {tour[0]}

            while unvisited:
                curr = tour[-1]
                # probability ∝ τ^α * η^β  where η = 1/distance
                probs = np.array([
                    (pheromone[curr][j] ** alpha) * ((1.0 / dist_matrix[curr][j]) ** beta)
                    if j in unvisited else 0
                    for j in range(n)
                ])
                probs /= probs.sum()
                nxt   = np.random.choice(n, p=probs)
                tour.append(nxt)
                unvisited.remove(nxt)

            tour_len = (sum(dist_matrix[tour[i]][tour[i+1]] for i in range(n-1))
                        + dist_matrix[tour[-1]][tour[0]])
            all_tours.append(tour)
            all_lens.append(tour_len)

            if tour_len < best_len:
                best_len, best_tour = tour_len, tour

        # evaporate pheromone
        pheromone *= (1 - rho)

        # deposit pheromone proportional to tour quality
        for tour, length in zip(all_tours, all_lens):
            for i in range(n):
                a, b = tour[i], tour[(i + 1) % n]
                pheromone[a][b] += Q / length
                pheromone[b][a] += Q / length

    print(f"ACO best tour length: {best_len:.2f}  tour: {best_tour}")
    return best_tour, best_len


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — CONSTRAINT SATISFACTION PROBLEM (CSP)
# ─────────────────────────────────────────────────────────────────────────────

class CSP:
    """
    Generic CSP solver using backtracking + forward checking + arc consistency.
    Example: Map-Coloring — Australia with 3 colors.
    """

    def __init__(self, variables, domains, constraints):
        self.variables   = variables
        self.domains     = {v: list(d) for v, d in domains.items()}
        self.constraints = constraints  # list of (var1, var2) meaning they must differ

    def is_consistent(self, var, value, assignment):
        """Check if assigning value to var violates any constraint."""
        for (v1, v2) in self.constraints:
            if v1 == var and v2 in assignment and assignment[v2] == value:
                return False
            if v2 == var and v1 in assignment and assignment[v1] == value:
                return False
        return True

    def forward_check(self, var, value, domains):
        """Remove `value` from neighbors' domains after assigning var=value."""
        reduced = {}
        for (v1, v2) in self.constraints:
            neighbor = None
            if v1 == var: neighbor = v2
            if v2 == var: neighbor = v1
            if neighbor and neighbor not in reduced:
                new_domain = [v for v in domains[neighbor] if v != value]
                if not new_domain:
                    return None   # domain wipe-out → failure
                reduced[neighbor] = new_domain
        new_domains = dict(domains)
        new_domains.update(reduced)
        return new_domains

    def backtrack(self, assignment, domains):
        if len(assignment) == len(self.variables):
            return assignment

        # pick next unassigned variable
        var = next(v for v in self.variables if v not in assignment)

        for value in domains[var]:
            if self.is_consistent(var, value, assignment):
                assignment[var] = value
                new_domains = self.forward_check(var, value, domains)
                if new_domains is not None:
                    result = self.backtrack(assignment, new_domains)
                    if result:
                        return result
                del assignment[var]

        return None

    def solve(self):
        return self.backtrack({}, self.domains)


# Australia map-coloring
# variables  = ['WA','NT','SA','Q','NSW','V','T']
# domains    = {v: ['R','G','B'] for v in variables}
# constraints= [('WA','NT'),('WA','SA'),('NT','SA'),('NT','Q'),
#               ('SA','Q'),('SA','NSW'),('SA','V'),('Q','NSW'),('NSW','V')]
# csp = CSP(variables, domains, constraints)
# print(csp.solve())


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — ADVERSARIAL SEARCH
# ─────────────────────────────────────────────────────────────────────────────

# ── 7.1 Minimax ──────────────────────────────────────────────────────────────
def minimax(node, depth, is_maximizing, get_children, evaluate):
    """
    Minimax for two-player zero-sum games.
    node           — current game state
    depth          — how deep to search
    is_maximizing  — True if current player is MAX
    get_children   — function(node) → list of child nodes
    evaluate       — function(node) → numeric score (terminal/depth-0 heuristic)
    """
    children = get_children(node)

    if depth == 0 or not children:
        return evaluate(node), node

    if is_maximizing:
        best_val, best_node = float('-inf'), None
        for child in children:
            val, _ = minimax(child, depth - 1, False, get_children, evaluate)
            if val > best_val:
                best_val, best_node = val, child
        return best_val, best_node
    else:
        best_val, best_node = float('inf'), None
        for child in children:
            val, _ = minimax(child, depth - 1, True, get_children, evaluate)
            if val < best_val:
                best_val, best_node = val, child
        return best_val, best_node

# ── 7.2 Alpha-Beta Pruning ───────────────────────────────────────────────────
def alpha_beta(node, depth, alpha, beta, is_maximizing, get_children, evaluate):
    """
    Alpha-Beta Pruning — same as Minimax but prunes useless branches.
    alpha — best value MAX can guarantee (starts -inf)
    beta  — best value MIN can guarantee (starts +inf)
    """
    children = get_children(node)

    if depth == 0 or not children:
        return evaluate(node), node

    if is_maximizing:
        best_val, best_node = float('-inf'), None
        for child in children:
            val, _ = alpha_beta(child, depth - 1, alpha, beta, False,
                                get_children, evaluate)
            if val > best_val:
                best_val, best_node = val, child
            alpha = max(alpha, best_val)
            if beta <= alpha:           # β-cutoff (MIN won't allow this)
                break
        return best_val, best_node
    else:
        best_val, best_node = float('inf'), None
        for child in children:
            val, _ = alpha_beta(child, depth - 1, alpha, beta, True,
                                get_children, evaluate)
            if val < best_val:
                best_val, best_node = val, child
            beta = min(beta, best_val)
            if beta <= alpha:           # α-cutoff (MAX won't allow this)
                break
        return best_val, best_node


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — DECISION TREE (from scratch — ID3 with information gain)
# ─────────────────────────────────────────────────────────────────────────────

def entropy(labels):
    """H(S) = -Σ p_i * log2(p_i)"""
    n = len(labels)
    if n == 0: return 0
    counts = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    return -sum((c/n) * math.log2(c/n) for c in counts.values() if c)

def info_gain(data, feature_idx, target_idx=-1):
    """Information Gain = H(parent) - weighted H(children)."""
    labels  = [row[target_idx] for row in data]
    h_parent = entropy(labels)

    values = set(row[feature_idx] for row in data)
    weighted_h = 0
    for v in values:
        subset = [row for row in data if row[feature_idx] == v]
        weighted_h += (len(subset) / len(data)) * entropy([r[target_idx] for r in subset])

    return h_parent - weighted_h

def id3(data, features, target_idx=-1):
    """
    ID3 Decision Tree (recursive).
    data     — list of records (each record is a list of values)
    features — list of (name, column_index) tuples still available to split on
    Returns  — nested dict representing the tree
    """
    labels = [row[target_idx] for row in data]

    # all same class → leaf
    if len(set(labels)) == 1:
        return labels[0]

    # no features left → majority vote
    if not features:
        return max(set(labels), key=labels.count)

    # choose best feature
    best_feat = max(features, key=lambda f: info_gain(data, f[1], target_idx))
    tree      = {best_feat[0]: {}}

    remaining = [f for f in features if f != best_feat]
    values    = set(row[best_feat[1]] for row in data)

    for v in values:
        subset = [row for row in data if row[best_feat[1]] == v]
        if not subset:
            tree[best_feat[0]][v] = max(set(labels), key=labels.count)
        else:
            tree[best_feat[0]][v] = id3(subset, remaining, target_idx)

    return tree

def predict_dt(tree, sample, feature_names):
    """Traverse the ID3 tree for a single sample."""
    if not isinstance(tree, dict):
        return tree
    feat  = list(tree.keys())[0]
    idx   = feature_names.index(feat)
    value = sample[idx]
    subtree = tree[feat].get(value)
    if subtree is None:
        return None
    return predict_dt(subtree, sample, feature_names)


# sklearn Decision Tree (clean one-liner equivalent)
def sklearn_decision_tree_example():
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.preprocessing import LabelEncoder

    # 'Buys Computer' dataset (condensed)
    data = [
        ['<=30','High','No','Fair','No'],
        ['<=30','High','No','Excellent','No'],
        ['31-40','High','No','Fair','Yes'],
        ['>40','Medium','No','Fair','Yes'],
        ['>40','Low','Yes','Fair','Yes'],
        ['>40','Low','Yes','Excellent','No'],
        ['31-40','Low','Yes','Excellent','Yes'],
        ['<=30','Medium','No','Fair','No'],
        ['<=30','Low','Yes','Fair','Yes'],
        ['>40','Medium','Yes','Fair','Yes'],
        ['<=30','Medium','Yes','Excellent','Yes'],
        ['31-40','Medium','No','Excellent','Yes'],
        ['31-40','High','Yes','Fair','Yes'],
        ['>40','Medium','No','Excellent','No'],
    ]

    headers = ['Age','Income','Student','Credit','BuysComputer']
    X_raw   = [row[:-1] for row in data]
    y_raw   = [row[-1]  for row in data]

    # encode categorical → integers
    encoders = [LabelEncoder() for _ in range(len(headers) - 1)]
    X = np.column_stack([enc.fit_transform([r[i] for r in X_raw])
                         for i, enc in enumerate(encoders)])
    le_y = LabelEncoder()
    y    = le_y.fit_transform(y_raw)

    clf = DecisionTreeClassifier(criterion='entropy', random_state=0)
    clf.fit(X, y)
    print("sklearn DT accuracy (train):", clf.score(X, y))
    return clf


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9 — ARTIFICIAL NEURAL NETWORK (ANN from scratch)
# ─────────────────────────────────────────────────────────────────────────────

class ANN:
    """
    Fully-connected feedforward ANN with one hidden layer.
    Training: backpropagation + gradient descent.
    Activation: sigmoid.
    """

    def __init__(self, input_size, hidden_size, output_size, lr=0.1):
        # Xavier initialisation
        self.lr = lr
        self.W1 = np.random.randn(input_size,  hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def sigmoid_deriv(a):
        return a * (1 - a)

    def forward(self, X):
        self.z1 = X  @ self.W1 + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def backward(self, X, y):
        m     = X.shape[0]
        dz2   = self.a2 - y                          # output error
        dW2   = self.a1.T @ dz2 / m
        db2   = dz2.mean(axis=0, keepdims=True)

        da1   = dz2 @ self.W2.T
        dz1   = da1 * self.sigmoid_deriv(self.a1)   # hidden layer error
        dW1   = X.T @ dz1 / m
        db1   = dz1.mean(axis=0, keepdims=True)

        # gradient descent update
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=1000):
        for epoch in range(epochs):
            self.forward(X)
            self.backward(X, y)
            if epoch % 200 == 0:
                loss = np.mean((self.a2 - y) ** 2)
                print(f"Epoch {epoch:4d}  MSE Loss: {loss:.6f}")

    def predict(self, X):
        return (self.forward(X) >= 0.5).astype(int)


# XOR problem — cannot be solved by single-layer perceptron
# X = np.array([[0,0],[0,1],[1,0],[1,1]])
# y = np.array([[0],[1],[1],[0]])
# ann = ANN(input_size=2, hidden_size=4, output_size=1, lr=0.5)
# ann.train(X, y, epochs=5000)
# print("Predictions:", ann.predict(X).T)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10 — BASIC ROS COMMANDS (reference)
# ─────────────────────────────────────────────────────────────────────────────

ROS_COMMANDS = """
# ─── BASIC ROS COMMANDS (ROS 1 / ROS 2) ────────────────────────────────────

# ── Environment Setup ───────────────────────────────────────────────────────
source /opt/ros/noetic/setup.bash            # source ROS 1 (noetic)
source /opt/ros/humble/setup.bash            # source ROS 2 (humble)

# ── Core Commands ───────────────────────────────────────────────────────────
roscore                                      # start ROS master (ROS 1 only)
rosrun <package> <node>                      # run a single node
roslaunch <package> <file.launch>            # launch multiple nodes via launch file

# ── Node Management ─────────────────────────────────────────────────────────
rosnode list                                 # list all active nodes
rosnode info  /node_name                     # info about a node
rosnode kill  /node_name                     # kill a specific node

# ── Topic Commands ──────────────────────────────────────────────────────────
rostopic list                                # list all active topics
rostopic echo /topic_name                    # print messages published on topic
rostopic pub  /topic std_msgs/String "data: 'Hello'"   # publish one message
rostopic hz   /topic_name                    # show publish rate (Hz)
rostopic info /topic_name                    # show topic type / publishers / subscribers

# ── Message & Service ───────────────────────────────────────────────────────
rosmsg show   std_msgs/String                # show message definition
rosservice list                              # list all services
rosservice call /service_name args           # call a service

# ── Parameter Server ────────────────────────────────────────────────────────
rosparam list                                # list all parameters
rosparam get  /param_name                    # get parameter value
rosparam set  /param_name value              # set parameter value

# ── Packages ────────────────────────────────────────────────────────────────
catkin_create_pkg my_pkg rospy std_msgs      # create a new ROS package (catkin)
catkin_make                                  # build workspace (ROS 1)
colcon build                                 # build workspace (ROS 2)

# ── Logging / Bag Files ─────────────────────────────────────────────────────
rosbag record -a                             # record all topics to .bag file
rosbag play  my_bag.bag                      # replay a bag file
rosbag info  my_bag.bag                      # show bag file info

# ── RViz & rqt ──────────────────────────────────────────────────────────────
rviz                                         # launch visualiser
rqt_graph                                    # show node/topic graph
rqt_console                                  # view log messages

# ── ROS 2 Equivalents ───────────────────────────────────────────────────────
ros2 node list
ros2 topic list
ros2 topic echo /topic_name
ros2 topic pub  /topic std_msgs/msg/String "data: 'Hello'"
ros2 run  <package> <executable>
ros2 launch <package> <file.launch.py>
ros2 param list
ros2 bag record -a
ros2 bag play   my_bag
"""

# Print ROS commands reference
# print(ROS_COMMANDS)


# ─────────────────────────────────────────────────────────────────────────────
# QUICK DEMO — uncomment any block to run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 60)
    print("BFS:", bfs(graph, 'A', 'G'))
    print("DFS:", dfs(graph, 'A', 'G'))
    print("UCS:", ucs(weighted_graph, 'A', 'G'))
    print("IDS:", ids(graph, 'A', 'G'))
    print("LDS:", lds(graph, 'A', 'G', limit=4))
    print("Bidirectional BFS:", bidirectional_bfs(graph, 'A', 'G'))

    print("=" * 60)
    print("Greedy BFS:", greedy_bfs(weighted_graph, 'A', 'G', heuristic))
    print("A*:", a_star(weighted_graph, 'A', 'G', heuristic))

    print("=" * 60)
    genetic_algorithm("HELLO")

    print("=" * 60)
    pso(lambda x: sum(xi**2 for xi in x), dim=2)

    print("=" * 60)
    dist = np.array([
        [0, 2, 9, 10],
        [1, 0, 6, 4],
        [15, 7, 0, 8],
        [6, 3, 12, 0]
    ], dtype=float)
    aco_tsp(dist, n_ants=5, iterations=50)

    print("=" * 60)
    variables   = ['WA','NT','SA','Q','NSW','V','T']
    domains     = {v: ['R','G','B'] for v in variables}
    constraints = [('WA','NT'),('WA','SA'),('NT','SA'),('NT','Q'),
                   ('SA','Q'),('SA','NSW'),('SA','V'),('Q','NSW'),('NSW','V')]
    csp = CSP(variables, domains, constraints)
    print("CSP solution:", csp.solve())

    print("=" * 60)
    # ID3 on small dataset
    data_dt = [
        ['Sunny','Hot','High','Weak','No'],
        ['Sunny','Hot','High','Strong','No'],
        ['Overcast','Hot','High','Weak','Yes'],
        ['Rain','Mild','High','Weak','Yes'],
        ['Rain','Cool','Normal','Weak','Yes'],
        ['Rain','Cool','Normal','Strong','No'],
        ['Overcast','Cool','Normal','Strong','Yes'],
        ['Sunny','Mild','High','Weak','No'],
        ['Sunny','Cool','Normal','Weak','Yes'],
        ['Rain','Mild','Normal','Weak','Yes'],
    ]
    feats = [('Outlook',0),('Temp',1),('Humidity',2),('Wind',3)]
    tree  = id3(data_dt, feats, target_idx=-1)
    print("ID3 tree:", tree)

    print("=" * 60)
    X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
    y = np.array([[0],[1],[1],[0]],         dtype=float)
    ann = ANN(input_size=2, hidden_size=4, output_size=1, lr=0.5)
    ann.train(X, y, epochs=1000)
    print("ANN XOR predictions:", ann.predict(X).T)

    print("=" * 60)
    print("ROS Commands printed below:")
    print(ROS_COMMANDS)
