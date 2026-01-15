import numpy as np

def ReLU(x): return np.maximum(0,x)
def softmax(z): return np.exp(z)/np.sum(np.exp(z))

# ----------------------------
# Génération des labels S2
# ----------------------------
def rule_S2(T,C):
    low = ["gris","blanc","autre"]
    high = ["noir","châtain","blond"]

    if (160 <= T <= 190) and (C in high):
        return np.array([1,0,0])     # ÉLEVÉ
    if (T<150 or T>200) and (C in low):
        return np.array([0,0,1])     # FAIBLE
    return np.array([0,1,0])         # MOYEN

# Exemple d'inférence
print("Homme 201 gris →", rule_S2(201,"gris"))
print("Femme 185 blond →", rule_S2(185,"blond"))
print("159 noir →", rule_S2(159,"noir"))
