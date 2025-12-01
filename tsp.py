# ga_tsp_bays29.py
# Genetic Algorithm untuk TSP — instance bays29

import math, random
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

random.seed(42)

# ==========================
# 1. LOAD DATASET
# ==========================
coords_df = pd.read_csv("bays29.csv")
coords = coords_df[["x","y"]].values.tolist()
n_cities = len(coords)

# ==========================
# 2. BUAT DISTANCE MATRIX
# ==========================
def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

dist = [[euclidean(coords[i], coords[j]) for j in range(n_cities)] 
        for i in range(n_cities)]

# ==========================
# 3. FUNGSI FITNESS & DISTANCE
# ==========================
def total_distance(route):
    d = 0.0
    for i in range(len(route)):
        a = route[i]
        b = route[(i + 1) % len(route)]
        d += dist[a][b]
    return d

def fitness(route):
    return 1.0 / (total_distance(route) + 1e-9)

# ==========================
# 4. INISIALISASI POPULASI
# ==========================
def random_route():
    r = list(range(n_cities))
    random.shuffle(r)
    return r

# ==========================
# 5. ROULETTE WHEEL SELECTION
# ==========================
def roulette(pop, fitnesses):
    total_f = sum(fitnesses)
    pick = random.random() * total_f
    curr = 0.0
    for ind, f in zip(pop, fitnesses):
        curr += f
        if curr >= pick:
            return ind
    return pop[-1]

# ==========================
# 6. ORDER CROSSOVER (OX)
# ==========================
def order_crossover(p1, p2):
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))
    child = [-1] * size
    child[a:b+1] = p1[a:b+1]

    idx = 0
    for i in range(size):
        if child[i] == -1:
            while p2[idx] in child:
                idx += 1
            child[i] = p2[idx]
    return child

# ==========================
# 7. SWAP MUTATION
# ==========================
def swap_mutation(route, prob):
    r = route[:]
    for i in range(len(r)):
        if random.random() < prob:
            j = random.randrange(len(r))
            r[i], r[j] = r[j], r[i]
    return r

# ==========================
# 8. GA MAIN LOOP
# ==========================
def run_ga(pop_size=120, generations=400, pc=0.9, pm=0.15, elitism=2):
    pop = [random_route() for _ in range(pop_size)]
    best_history = []
    best_ind = None
    best_dist = float("inf")

    for gen in range(generations):
        fits = [fitness(ind) for ind in pop]
        dists = [total_distance(ind) for ind in pop]

        # update best
        for ind, d in zip(pop, dists):
            if d < best_dist:
                best_dist = d
                best_ind = ind[:]

        best_history.append(best_dist)

        # elitism
        new_pop = []
        sorted_pop = sorted(pop, key=lambda r: total_distance(r))
        for e in range(elitism):
            new_pop.append(sorted_pop[e][:])

        # breeding
        while len(new_pop) < pop_size:
            p1 = roulette(pop, fits)
            p2 = roulette(pop, fits)

            if random.random() < pc:
                c1 = order_crossover(p1, p2)
                c2 = order_crossover(p2, p1)
            else:
                c1, c2 = p1[:], p2[:]

            c1 = swap_mutation(c1, pm)
            c2 = swap_mutation(c2, pm)

            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = new_pop

        if (gen+1) % 50 == 0:
            print(f"Gen {gen+1} — best distance: {best_dist:.4f}")

    return best_ind, best_dist, best_history

# ==========================
# 9. RUN GA
# ==========================
start = datetime.now()
best_route, best_distance, history = run_ga()
elapsed = datetime.now() - start

print("\n=== HASIL GA TSP BAY29 ===")
print("Best distance :", best_distance)
print("Best route    :", best_route)
print("Time elapsed  :", elapsed.total_seconds(), "seconds")

# ==========================
# 10. PLOT RUTE TERBAIK
# ==========================
xs = [coords[i][0] for i in best_route] + [coords[best_route[0]][0]]
ys = [coords[i][1] for i in best_route] + [coords[best_route[0]][1]]

plt.figure(figsize=(8,6))
plt.plot(xs, ys, marker='o')
plt.title(f'Best Route (distance = {best_distance:.4f})')
plt.xlabel('X'); plt.ylabel('Y')
plt.grid(True)
plt.show()

# ==========================
# 11. PLOT HISTORY (DISTANCE PER GENERATION)
# ==========================
plt.figure(figsize=(8,4))
plt.plot(history)
plt.title("Best Distance per Generation")
plt.xlabel("Generation")
plt.ylabel("Distance")
plt.grid(True)
plt.show()
