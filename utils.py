
import numpy as np

def find_min(data, axis):
    return np.min(data, axis=axis)

def find_max(data, axis):
    return np.max(data, axis=axis)

def normalize(data, axis):
    if axis == 0:
        min_val = np.min(data, axis=0)
        max_val = np.max(data, axis=0)
    else:
        min_val = np.min(data, axis=1).reshape(-1, 1)
        max_val = np.max(data, axis=1).reshape(-1, 1)

    return (data - min_val) / (max_val - min_val)

def find_mean(data, axis):
    return np.mean(data, axis=axis)

def find_std(data):
    return np.std(data)