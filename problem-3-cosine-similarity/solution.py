import numpy as np
def solve(a, b):
    """Implement Cosine Similarity from the mathematical contract in README.md."""
    score = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
    return score
