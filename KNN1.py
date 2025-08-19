import numpy as np
from collections import Counter
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def distance(x1 ,x2):
    return np.sqrt(np.sum((x1-x2)**2))

class KNN():
    def __init__(self, n_samples):
        self.x_train = None 
        self.y_train = None 
        self.n_samples = n_samples

    def fit(self ,x_train , y_train):
        self.x_train = x_train
        self.y_train = y_train 

    def predict(self, x_test):
        prediction = [self._predict(x) for x in x_test]
        return prediction

    def _predict(self , x):
        distances = [distance(x , x_train_point) for x_train_point in self.x_train]
        indicies_of_n_nearst_neighbours = np.argsort(distances)[:self.n_samples]
        points_to_be_checked = self.y_train[indicies_of_n_nearst_neighbours]
        most_common = Counter(points_to_be_checked).most_common(1)[0][0]
        return most_common


iris = datasets.load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

knn = KNN(n_samples=3)
knn.fit(X_train, y_train)

predictions = knn.predict(X_test)

acc = accuracy_score(y_test, predictions)
print("Accuracy:", acc)


               
