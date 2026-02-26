import numpy as np

# ==========================================================
# Reaction probability function (discrete model from PDF)
# ==========================================================
def reaction_probabilities(x1, x2, x3):
    a1 = 0.5 * x1 * (x1 - 1) * x2
    a2 = x1 * x3 * (x3 - 1)
    a3 = 3 * x2 * x3
    a0 = a1 + a2 + a3
    return a1/a0, a2/a0, a3/a0


# ==========================================================
# ====================== PART 1(a) =========================
# Long trajectory — time-average probability estimate
# ==========================================================

print("----- PART 1(a) -----")

# Initial state for Part (a)
x1, x2, x3 = 110, 26, 55

N_steps = 100000  # length of trajectory

count_C1 = 0
count_C2 = 0
count_C3 = 0

for _ in range(N_steps):

    p1, p2, p3 = reaction_probabilities(x1, x2, x3)
    r = np.random.rand()

    # Reaction update
    if r < p1:
        x1 -= 2
        x2 -= 1
        x3 += 4
    elif r < p1 + p2:
        x1 -= 1
        x3 -= 2
        x2 += 3
    else:
        x2 -= 1
        x3 -= 1
        x1 += 2

    # Check conditions AFTER update
    if x1 >= 150:
        count_C1 += 1
    if x2 < 10:
        count_C2 += 1
    if x3 > 100:
        count_C3 += 1

print("Estimated probabilities (time-average):")
print("Pr(C1) =", count_C1 / N_steps)
print("Pr(C2) =", count_C2 / N_steps)
print("Pr(C3) =", count_C3 / N_steps)


# ==========================================================
# ====================== PART 1(b) =========================
# Independent trials — exactly 7 reaction firings
# ==========================================================

print("\n----- PART 1(b) -----")

initial_state = np.array([9, 8, 7])
N_trials = 70000

def run_one_trial():
    x1, x2, x3 = initial_state.copy()

    for _ in range(7):

        p1, p2, p3 = reaction_probabilities(x1, x2, x3)
        r = np.random.rand()

        if r < p1:
            x1 -= 2
            x2 -= 1
            x3 += 4
        elif r < p1 + p2:
            x1 -= 1
            x3 -= 2
            x2 += 3
        else:
            x2 -= 1
            x3 -= 1
            x1 += 2

    return x1, x2, x3


results = np.array([run_one_trial() for _ in range(N_trials)])

means = np.mean(results, axis=0)
variances = np.var(results, axis=0)

print("Mean after 7 steps:")
print("E[X1] =", means[0])
print("E[X2] =", means[1])
print("E[X3] =", means[2])

print("\nVariance after 7 steps:")
print("Var[X1] =", variances[0])
print("Var[X2] =", variances[1])
print("Var[X3] =", variances[2])