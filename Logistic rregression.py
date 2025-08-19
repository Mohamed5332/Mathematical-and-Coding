import numpy as np
def sigmoid(x):
    return (1 / (1 + np.exp(-x)))
 
class LogisiticRegression():
    def __init__(self, learning_rate = 0.001 , max_iter = 10000):
        self.learning_rate = learning_rate 
        self.max_iter = max_iter
        self.weights = None
        self.bias = None 

    def fit(self, x , y):
        y = y.reshape(-1, 1)
        n_samples , n_features = x.shape 
        self.bias = 1 
        self.weights = np.zeros(n_features).reshape(-1 , 1)
        for _ in range(self.max_iter):
            linear_y_pred = np.dot(x,self.weights) + self.bias
            logistic_y = sigmoid(linear_y_pred)
            error = (-1/n_samples) * np.sum(y * np.log(logistic_y + 1e-15) + (1-y) * np.log((1 - logistic_y) + 1e-15))
            print(f"Error in the loop {_} is : {error}")
            dw = (1/n_samples) * np.dot(x.T , (logistic_y - y))
            db = (1/n_samples) * np.sum(logistic_y - y)
            self.weights = self.weights - self.learning_rate * dw 
            self.bias = self.bias - self.learning_rate * db 
    
    def predict(self , x) : 
        y_pred_linear = np.dot(x , self.weights) + self.bias
        y_pred_proba = sigmoid(y_pred_linear)
        y_pred = np.array([1 if item >= 0.5 else 0 for item in y_pred_proba])
        return y_pred 
 
    def accuracy_score(self , y_pred , y_true):
        return np.sum((y_pred==y_true).astype(int))/y_pred.shape[0]
         




    

