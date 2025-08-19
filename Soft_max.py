import numpy as np 
def soft_max(x):
    x = x - np.max(x) # handle over flow...
    return np.exp(x) / np.sum(np.exp(x)) # apply equation...


# example usage....
x = [1,3,4,6]
print(soft_max(x))
print(np.sum(soft_max(x))) 