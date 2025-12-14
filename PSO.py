import random
import math

# -------------------------------
# Parameters
# -------------------------------
num_particles = 3
dimensions = 5
max_iter = 10

w = 0.5
c1 = 1.5
c2 = 2.0

# -------------------------------
# Sigmoid function
# -------------------------------
def sigmoid(v):
    return 1 / (1 + math.exp(-v))

# -------------------------------
# Fitness function
# -------------------------------
def fitness(position):
    if position == [1,0,1,0,1]:
        return 0.85
    if position == [1,0,1,1,0]:
        return 0.87
    return 0.80

# -------------------------------
# Initialize particles
# -------------------------------
particles = []
velocities = []
pbest = []
pbest_fitness = []

for _ in range(num_particles):
    pos = [random.randint(0,1) for _ in range(dimensions)]
    vel = [0.0 for _ in range(dimensions)]
    
    particles.append(pos)
    velocities.append(vel)
    pbest.append(pos[:])
    pbest_fitness.append(fitness(pos))

# -------------------------------
# Initialize global best
# -------------------------------
gbest = pbest[pbest_fitness.index(max(pbest_fitness))]
gbest_fitness = max(pbest_fitness)

print(f"Iteration 1:")
print(f"Initial global best: {gbest} ({gbest_fitness})")

# -------------------------------
# PSO Loop
# -------------------------------
for iteration in range(2, max_iter + 1):

    for i in range(num_particles):
        for d in range(dimensions):

            r1 = random.random()
            r2 = random.random()

            velocities[i][d] = (
                w * velocities[i][d]
                + c1 * r1 * (pbest[i][d] - particles[i][d])
                + c2 * r2 * (gbest[d] - particles[i][d])
            )

            prob = sigmoid(velocities[i][d])
            particles[i][d] = 1 if random.random() < prob else 0

        # Evaluate fitness
        current_fitness = fitness(particles[i])

        # Update personal best
        if current_fitness > pbest_fitness[i]:
            pbest[i] = particles[i][:]
            pbest_fitness[i] = current_fitness

    # Update global best
    best_index = pbest_fitness.index(max(pbest_fitness))
    if pbest_fitness[best_index] > gbest_fitness:
        gbest = pbest[best_index][:]
        gbest_fitness = pbest_fitness[best_index]

    print(f"{iteration}. Iteration:")
    if iteration == max_iter:
        print(f"Final global best: {gbest} ({gbest_fitness})")
    else:
        print(f"New global best: {gbest} ({gbest_fitness})")
