import numpy as np
def step_function(x):
    return np.where(x >= 0 , 1 , 0)
 
class perceptron():
    def __init__(self, max_iter = 1000 , lr = 0.001):
        self.max_iter = max_iter
        self.learning_rate = lr
        self.weights = None
        self.bias = None 

    def fit(self , x_train , y_train):
        y_train = y_train.reshape(-1,1)
        n_samples , n_features = x_train.shape
        self.weights = np.zeros(n_features).reshape(-1,1)
        self.bias = 1 
        for _ in range(self.max_iter):
            y_pred = step_function(np.dot(x_train, self.weights) + self.bias)
            dw = np.dot(x_train.T , (y_pred - y_train))
            db = np.sum(y_pred - y_train)
            self.weights = self.weights - self.learning_rate * dw 
            self.bias = self.bias - self.learning_rate * db 

    def predict(self, x_test) : 
        prediction = step_function(np.dot(x_test , self.weights) + self.bias) 
        return prediction



X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])  

model = perceptron(max_iter=1000 , lr=0.01)
model.fit(X, y)

print("Predictions for AND gate :", model.predict(X).flatten())           


X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 1, 1, 1])  

model = perceptron(max_iter=1000, lr=0.01)
model.fit(X, y)

print("Predictions for OR gate :", model.predict(X).flatten())