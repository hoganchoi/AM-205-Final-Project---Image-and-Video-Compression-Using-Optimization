import numpy as np
from tqdm import tqdm

def als_optimize(res, u, v, thresh):
    err1 = 0
    err2 = np.linalg.norm(res - (u @ v.T))

    while abs(err2 - err1) >= thresh:
        u_norm = u.T @ u
        v = (res.T @ u) / u_norm

        v_norm = v.T @ v
        u = (res @ v) / v_norm

        err1 = err2
        err2 = np.linalg.norm(res - (u @ v.T))

    return u, v

def als_method(img, thresh_val, rank = None, starts = None):
    h, w = img.shape

    U, S, V = np.zeros((h, h)), np.zeros(h), np.zeros((h, w))
    res = img

    if rank is None:
        rank = h

    terms = []

    for i in tqdm(range(rank), desc = "Optimizing Vectors (ALS Method)"):
        if starts is None:
            u = np.random.randn(h, 1)
            v = np.random.randn(w, 1)
        else:
            u, v = starts[i]

        u_new, v_new = als_optimize(res, u, v, thresh = thresh_val)
        terms.append((u_new, v_new))

        sigma = np.linalg.norm(u_new) * np.linalg.norm(v_new)
        u_norm = u_new / np.linalg.norm(u_new)
        v_norm = v_new / np.linalg.norm(v_new)

        U[:, i] = u_norm.flatten()
        S[i] = sigma
        V[i, :] = v_norm.flatten()

        res = res - (u_new @ v_new.T)

    return U, S, V, terms
