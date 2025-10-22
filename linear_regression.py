import numpy as np
import matplotlib.pyplot as plt


class linear_regression ():
    def __init__ (self, learning_rate =0.01, number_of_iterations=5000 ):
        self.learning_rate = learning_rate
        self.number_of_iterations = number_of_iterations
        self.theta_0 = 0
        self.theta_1 = 0
    
    def hypothesis (self, input):
         return self.theta_0 + self.theta_1 * input
    
    def cost_function (self, X, y):
       return np.mean((self.hypothesis(X) - y)**2)
    
    def gradient_Descent (self, X, y):
        m = len(X)
        for iteration in range(self.number_of_iterations):
            self.theta_0 -= self.learning_rate * (1/m) * np.sum(self.hypothesis(X) - y)
            self.theta_1 -= self.learning_rate * (1/m) * np.sum((self.hypothesis(X) - y) * X)
        
    def fit(self, X, y):
        return self.gradient_Descent(X,y)

    def predict(self, X):
        return self.hypothesis(X)
    
    def plot(self, X, y):
        plt.scatter(X, y)
        plt.xlabel('sq.ft')
        plt.ylabel('Price')
        plt.plot(X, self.predict(X))
        plt.show()

X = np.array([1,2,3,4,5])
y = np.array([2,5,6,10,20])
model = linear_regression()
model.fit(X, y)
print(f"θ₀={model.theta_0}, θ₁={model.theta_1}")
model.plot(X, y)


