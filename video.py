import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

VIDEO_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
VIDEO_PATH = Path(__file__).resolve().parent / "data" / "vtest.avi"


def download_video(url=VIDEO_URL, path=VIDEO_PATH):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_frames(path, n_frames):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 255.0)
    cap.release()
    return frames


def fit_rank1(R, u, v, method, thresh, alpha, max_iter):
    """Fit u v^T to R, starting from (u, v), until ||R - u v^T||_F changes by less than thresh."""
    err_old, err = 0.0, np.linalg.norm(R - u @ v.T)
    n_iter = 0
    while abs(err - err_old) >= thresh and n_iter < max_iter:   # also stops if err is NaN
        if method == "als":             # exact least squares in v, then in u
            v = R.T @ u / (u.T @ u)
            u = R @ v / (v.T @ v)
        else:                           # one gradient step in u and v together
            G = -2 * (R - u @ v.T)
            u, v = u - alpha * (G @ v), v - alpha * (G.T @ u)
        err_old, err = err, np.linalg.norm(R - u @ v.T)
        n_iter += 1
    return u, v


def compress_frame(A, k, method="als", thresh=1e-2, starts=None, seed=0, eta=0.9, max_iter=2000):
    m, n = A.shape
    rng = np.random.default_rng(seed)
    R, s, terms = A, np.linalg.norm(A), []
    for j in range(k):
        if starts is None:
            u, v = rng.standard_normal((m, 1)), rng.standard_normal((n, 1))
            if method == "gd":          # balanced start with ||u|| ||v|| = s
                u *= np.sqrt(s) / np.linalg.norm(u)
                v *= np.sqrt(s) / np.linalg.norm(v)
        else:
            u, v = starts[j]
            s = np.linalg.norm(u) * np.linalg.norm(v)
        u, v = fit_rank1(R, u, v, method, thresh, eta / (2 * s), max_iter)
        s = np.linalg.norm(u) * np.linalg.norm(v)
        terms.append((u, v))
        R = R - u @ v.T                 # deflation
    return terms


def compress_video(frames, k, method="als", thresh=1e-2, warm=True):
    all_terms, seconds, prev = [], [], None
    for l, A in enumerate(frames):
        t0 = time.perf_counter()
        terms = compress_frame(A, k, method, thresh, starts=prev if warm else None, seed=l)
        seconds.append(time.perf_counter() - t0)
        all_terms.append(terms)
        prev = terms
    return all_terms, np.array(seconds)


def reconstruct(terms):
    U = np.hstack([u for u, _ in terms])
    V = np.hstack([v for _, v in terms])
    return U @ V.T


if __name__ == "__main__":
    K, THRESH, N_FRAMES = 20, 1e-2, 30
    frames = load_frames(download_video(), N_FRAMES)

    # reference: LAPACK's SVD of every frame (its time, and the optimal rank-K error)
    t_svd, e_svd = [], []
    for A in frames:
        t0 = time.perf_counter()
        s = np.linalg.svd(A, full_matrices=False)[1]
        t_svd.append(time.perf_counter() - t0)
        e_svd.append(np.linalg.norm(s[K:]) / np.linalg.norm(s))
    h, w = frames[0].shape
    print(f"{len(frames)} frames of {h}x{w}, k = {K}, threshold = {THRESH:g} (medians over frames 2-{len(frames)})")
    print(f"LAPACK SVD:       {1e3 * np.median(t_svd[1:]):4.0f} ms per frame")

    for method in ("als", "gd"):
        for warm in (False, True):
            with np.errstate(all="ignore"):     # GD can diverge
                all_terms, seconds = compress_video(frames, K, method, THRESH, warm)
                excess = np.array([np.linalg.norm(A - reconstruct(t)) / np.linalg.norm(A) / e - 1
                                   for A, t, e in zip(frames, all_terms, e_svd)])
            ok = np.isfinite(excess)
            line = (f"{method.upper()}, {'warm' if warm else 'cold'} start: {1e3 * np.median(seconds[1:]):4.0f} ms per frame, "
                    f"error {100 * np.median(excess[1:][ok[1:]]):.2f}% above the SVD's")
            print(line + (f", diverged on {np.sum(~ok)} of {len(frames)} frames" if not ok.all() else ""))
