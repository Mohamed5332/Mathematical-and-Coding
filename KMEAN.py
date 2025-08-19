import numpy as np

def distance(x1 , x2):
    return np.sqrt(np.sum((x1-x2)**2))

class Kmean():
    def __init__(self , n_clusters = 3 , max_iter = 1000):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.centroids = []
        self.clusters = {}
   
       
    def fit(self, x_train):
        indecies = np.random.choice(len(x_train) , size = self.n_clusters , replace = False)
        self.centroids = x_train[indecies]
        for _ in range(self.max_iter):
            self.clear_clusters()
            self.assignment(x_train)
            self.update_centroids()


    def clear_clusters(self):
        for i in range(self.n_clusters):
            self.clusters[i] = []
        
    

    def assignment(self , x_train):
        for point in x_train : 
            distance_ = [distance(point , centre) for centre in self.centroids]
            index_min = np.argmin(distance_)
            self.clusters[index_min].append(point)
    

    def update_centroids(self):
        for i in range(self.n_clusters):
            if len(self.clusters[i]) > 0 :
               self.centroids[i] = np.mean(self.clusters[i] , axis = 0)
            else: 
                pass   

    def predict(self , x_test): 
        prediction = []
        for point in x_test : 
            distances = [distance(point, centre) for centre in self.centroids]
            index = np.argmin(distances)
            prediction.append(index)
        return prediction            





data = np.array([
    [1.0, 2.0],
    [1.5, 1.8],
    [5.0, 8.0],
    [8.0, 8.0],
    [1.0, 0.6],
    [9.0, 11.0]
])

model = Kmean(n_clusters=2, max_iter=100)

model.fit(data)

print("Centroids after training:")
print(model.centroids)

test_points = np.array([
    [0.0, 0.0],
    [5.0, 5.0],
    [10.0, 10.0]
])

predictions = model.predict(test_points)

print("Predicted clusters for test points:")
for point, cluster in zip(test_points, predictions):
    print(f"Point {point} belongs to cluster {cluster}")


print("*" * 80)


from sklearn.cluster import KMeans
kmean = KMeans(n_clusters = 2 , max_iter = 1000)
kmean.fit(data)
print("Centroids after training:")
print(kmean.cluster_centers_)

test_points = np.array([
    [0.0, 0.0],
    [5.0, 5.0],
    [10.0, 10.0]
])

predictions = kmean.predict(test_points)

print("Predicted clusters for test points:")
for point, cluster in zip(test_points, predictions):
    print(f"Point {point} belongs to cluster {cluster}")