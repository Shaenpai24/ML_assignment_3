import numpy as np
def dot_own(A,B):
    return A@B.T
def norm_own(A):
    return np.sqrt(np.sum(A**2))
A = np.array([1,2,3])
B = np.array([4,5,6])
print(f"Dot Product of {A} and {B} using own function")
print(dot_own(A,B))
print("\n\n")
print(f"Dot product of {A} and {B} using numpy")
print(np.dot(A,B))
print("\n\n")
print(f"Norms of {A} amd {B} using Own functions")
print(norm_own(A))
print(norm_own(B))
print("\n\n")
print(f"Norm of {A} and {B}using numpy linear algebra module norm")
print(np.linalg.norm(A))
print(np.linalg.norm(B))
