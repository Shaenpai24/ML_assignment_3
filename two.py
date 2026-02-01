import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Own Functions
def own_mean(x):
    return sum(x) / len(x)
def own_var(x):
    me = own_mean(x)
    var = 0
    for i in range(len(x)):
        var += (x[i] - me)**2
    return var / (len(x) - 1)
def dataset_mean(x):
    return [np.mean(x[:,i]) for i in range(x.shape[1])]
def dataset_std(x):
    me = dataset_mean(x)
    return [np.std(x[:,i]) for i in range(x.shape[1])]
def dataset_var(x):
    return dataset_std(x)**2
df = pd.read_csv('data.csv')
df.head()
df["class"] = df["filename"].str.extract(r"(\d+)")
class1 = "172"
class2 = "173"
dc1 = df[df["class"] == class1]
dc2 = df[df["class"] == class2]
features = df.columns[df.columns.str.startswith("MFCC")]
X1 = dc1[features].values
X2 = dc2[features].values
print(f"The mean of X1 and X2 is {own_mean(X1[:,0])} and {own_mean(X2[:,0])}")
centeroid1 = X1.mean(axis=0)
centeroid2 = X2.mean(axis=0)
interclass_dist = np.linalg.norm(centeroid1 - centeroid2)
print(interclass_dist)
spread1 = X1.std(axis=0)
spread2 = X2.std(axis=0)
avg_spread1 = spread1.mean()
avg_spread2 = spread2.mean()
print(f"The Intraclass distances is {avg_spread1} and {avg_spread2}")
