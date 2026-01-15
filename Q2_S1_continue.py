import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# 1. Dataset
# --------------------------

def target_S1(G,T):
    if G == 0:  # homme
        return np.exp(-((T-180)/((195-165)/3))**2)
    else:       # femme
        return np.exp(-((T-170)/((185-155)/3))**2)

X = []
Y = []

for G in [0,1]:
    for T in range(10,211):
        X.append([G, T])
        Y.append(target_S1(G,T))

X = np.array(X, float)
Y = np.array(Y, float).reshape(-1,1)

# Normalisation optionnelle
X_norm = X.copy()
X_norm[:,1] = (X[:,1] - X[:,1].mean()) / X[:,1].std()

# --------------------------
# 2. Réseau 2-2-1 sigmoïde
# --------------------------

def sigmoid(x): return 1/(1+np.exp(-x))
def d_sigmoid(x): return sigmoid(x)*(1-sigmoid(x))

def train(X, Y, lr=0.1, epochs=2000):
    W1 = np.random.randn(2,2)*0.1
    b1 = np.zeros((1,2))
    W2 = np.random.randn(2,1)*0.1
    b2 = np.zeros((1,1))

    losses=[]

    for _ in range(epochs):
        # forward
        z1 = X@W1 + b1
        a1 = sigmoid(z1)
        z2 = a1@W2 + b2
        y_pred = sigmoid(z2)

        # loss
        loss = np.mean((Y - y_pred)**2)
        losses.append(loss)

        # backward
        dz2 = (y_pred - Y) * d_sigmoid(z2)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        dz1 = dz2 @ W2.T * d_sigmoid(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        # update
        W1 -= lr*dW1
        b1 -= lr*db1
        W2 -= lr*dW2
        b2 -= lr*db2

    return W1,b1,W2,b2,losses

# Training exemple
W1,b1,W2,b2,losses = train(X_norm, Y, lr=0.1)

plt.plot(losses)
plt.title("Loss")
plt.show()

# Test
def predict(G,T):
    xt = np.array([[G,(T-X[:,1].mean())/X[:,1].std()]])
    a1 = sigmoid(xt@W1+b1)
    return sigmoid(a1@W2+b2)[0,0]

print("Homme 165 →", predict(0,165))
print("Femme 185 →", predict(1,185))
