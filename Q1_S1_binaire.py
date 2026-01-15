import numpy as np

def step(x):
    return 1 if x >= 0 else 0

# Détection intervalles
def interval_165_195(T):
    return step(T - 165) * step(195 - T)

def interval_155_185(T):
    return step(T - 155) * step(185 - T)

# Réseau final
def S1(G, T):
    N1 = interval_165_195(T)
    N2 = interval_155_185(T)
    return step(N1*(1-G) + N2*G - 0.5)

# Tests
print("Homme 170 →", S1(0,170))
print("Femme 160 →", S1(1,160))
print("Femme 200 →", S1(1,200))
