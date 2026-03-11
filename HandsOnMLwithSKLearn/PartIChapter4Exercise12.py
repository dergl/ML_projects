#%%
# Import modules
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

#%%
eta = 0.1 # learning rate
n_iterations = 100
m = 100

def softmaxScores(
        parameterMatrix: NDArray,
        trainingBatch: NDArray
        ) -> NDArray:
    return parameterMatrix.T.dot(trainingBatch)

def softmaxProbabilities(
        parameterMatrix: NDArray,
        trainingBatch: NDArray
        ) -> NDArray:
    numberOfClasses = parameterMatrix.shape[1]
    exponentialSoftmaxScores = np.exp(softmaxScores(parameterMatrix, trainingBatch))
    return exponentialSoftmaxScores / np.sum(exponentialSoftmaxScores)

def computeNextIteration(
        currentTheta: NDArray,
        learningRate: float,
        trainingBatch: NDArray,
        targetValues: NDArray
        ) -> NDArray:
    numberTrainingSamples = trainingBatch.shape[0] # shape (m,n) ???
    gradient = (2/numberTrainingSamples) * trainingBatch.T.dot(trainingBatch.dot(currentTheta) - targetValues)
    return currentTheta - learningRate * gradient

X = 2 * np.random.rand(m, 1)
y = 4 + 3 * X + np.random.randn(m, 1)
X_b = np.c_[np.ones((m, 1)), X]

theta = np.random.randn(2,1)

# early stopping for softmax regression

thetas = [theta]
for iter in range(n_iterations):
    theta = computeNextIteration(theta, eta, X_b, y)
    thetas.append(theta)

#%%
# Plot data
plt.figure()
plt.scatter(X, y, color='blue', alpha=0.5)
plt.plot(X, X_b.dot(theta), color='red', linewidth=2)
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression')
plt.show()
