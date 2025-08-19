import numpy as np 
class LinearRegression(): 
    def __init__(self, learning_rate = 0.001 , max_iter = 10000):
        self.learning_rate = learning_rate 
        self.max_iter = max_iter 
        self.bias = None
        self.weights = None


    def fit(self , x , y):
        y = y.reshape(-1 , 1)
        n_samples , n_features = x.shape
        self.weights = np.zeros(n_features).reshape(-1,1)
        self.bias = 1
        for _ in range(self.max_iter): 
            y_pred = np.dot(x,self.weights) + self.bias
            error =  (1/n_samples) * np.sum(((y_pred - y)**2))
            print(f"Error in the loop {_} is : {error}")
            dw = 2 * (1/n_samples) * np.dot(x.T , (y_pred - y))
            db = 2 * (1/n_samples) * np.sum(y_pred - y)
            self.weights = self.weights - self.learning_rate * dw 
            self.bias = self.bias - self.learning_rate * db
    
    def predict(self,x):
        y_prediction = np.dot(x,self.weights) + self.bias
        return y_prediction     

    def MSE(self , y_pred , y_true):
        return np.mean((y_pred-y_true)**2)
    
       



        

