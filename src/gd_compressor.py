import numpy as np
from tqdm import tqdm

def grad_update(res, u, v, alpha):
    err_grad = -2 * (res - (u @ v.T))
    
    err_u = err_grad @ v
    err_v = err_grad.T @ u

    u_new = u - (alpha * err_u)
    v_new = v - (alpha * err_v)

    return u_new, v_new

def grad_optimize(res, u, v, alpha, thresh = 1e-3):
    err1 = 0
    err2 = np.linalg.norm(res - (u @ v.T))

    while abs(err2 - err1) >= thresh:
        u, v = grad_update(res, u, v, alpha)
        err1 = err2
        err2 = np.linalg.norm(res - (u @ v.T))

    return u, v

def grad_method(img, alpha, thresh_val, rank = None, starts = None):
    h, w = img.shape

    U, S, V = np.zeros((h, h)), np.zeros(h), np.zeros((h, w))
    res = img

    if rank is None:
        rank = h

    terms = []

    for i in tqdm(range(rank), desc = "Optimizing Vectors (GD Method)"):
        if starts is None:
            u = np.random.randn(h, 1)
            v = np.random.randn(w, 1)
        else:
            u, v = starts[i]

        u_new, v_new = grad_optimize(res, u, v, alpha = alpha, thresh = thresh_val)
        terms.append((u_new, v_new))

        sigma = np.linalg.norm(u_new) * np.linalg.norm(v_new)
        u_norm = u_new / np.linalg.norm(u_new)
        v_norm = v_new / np.linalg.norm(v_new)

        U[:, i] = u_norm.flatten()
        S[i] = sigma
        V[i, :] = v_norm.flatten()

        res = res - (u_new @ v_new.T)

    return U, S, V, terms