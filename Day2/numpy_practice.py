import numpy as np
# Create Array
arr=np.array([10,20,30,40,50])
print("Array:",arr)
# Operations
print("Add 10:",arr+10)
print("Multiply by 2:",arr*2)
# Broadcasting
print("Add 100:",arr+100)
# Indexing
print("First Element:",arr[0])
print("Third Element:",arr[2])
# Slicing
print("Slice:",arr[1:4])
# Basic Statistics
print("Sum:",np.sum(arr))
print("Mean:",np.mean(arr))
print("Maximum:",np.max(arr))
print("Minimum:",np.min(arr))