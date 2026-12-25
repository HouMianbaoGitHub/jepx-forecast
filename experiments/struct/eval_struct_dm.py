import numpy as np
from scipy import stats

def dm(e1, e2, lag=7):
    """Diebold-Mariano on daily mean absolute errors (e1 - e2 < 0 => model 1 better), Newey-West variance."""
    d = e1 - e2; n = len(d); dc = d - d.mean()
    v = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(v / n); return st, 2 * (1 - stats.norm.cdf(abs(st)))


