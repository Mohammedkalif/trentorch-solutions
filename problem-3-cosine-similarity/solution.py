import numpy as np
import math
def dot(a , b):
    result = 0
    for i in range(len(a)): 
        result += a[i]*b[i]
    return result
def magnitude(inp):
    sqSum = 0
    for i in range(len(inp)):
        sqSum += inp[i]**2
    return math.sqrt(sqSum)
def solve(a, b):
    """Implement Cosine Similarity from the mathematical contract in README.md."""
    numerator = dot(a,b)
    denomenater = magnitude(a)*magnitude(b)
    return numerator/denomenater
