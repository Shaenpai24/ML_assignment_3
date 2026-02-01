import numpy as np
import pandas as pd
import scipy as sc
df = pd.read_csv("data.csv")
df.head()
def minkowski_distance(X1,X2,p):
    n = len(X1)
    total = 0
    for i in range(n):
        total += abs(X1[i] - X2[i])**p
    return abs(total)**(1/p)
f1 = df["MFCC_0_mean"]
f2 = df["MFCC_1_mean"]
for i in range(1,11):
    print(minkowski_distance(f1,f2,i))
#A5
#Distance using my own function
print(f"Minkowksi distance using my own formula: {minkowski_distance(f1,f2,2)}")
#Distance using the scipy.spatial lib
print(f"Minkowski distance using the scipy.spatial module: {sc.spatial.distance.minkowski(f1,f2)}")
