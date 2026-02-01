import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
df = pd.read_csv('data.csv')
df.head()
feature = df["MFCC_0_mean"]
plt.hist(feature, bins=20)
plt.xlabel("MFCC_0 values")
plt.ylabel("Frequency")
plt.title("Histogram of MFCC_0")
plt.show()
