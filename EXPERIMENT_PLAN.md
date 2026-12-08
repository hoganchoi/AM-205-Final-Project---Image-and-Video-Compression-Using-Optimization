# AM 205 final paper: experiment plan

For Hogan, who writes and runs the code. Section 4 of the paper (`sections/4_experiments.tex`) contains
the same design in paper form, with orange placeholders for every number and figure. This file has the
details needed to implement it. Designed by Claude at Austin's request on Dec 6, 2026; no code was run.
The code itself should be yours: record any AI help with code in the page-zero AI statement.

Deadline: **Tue Dec 8, 5 pm** (Gradescope, PDF). Three experiments, like the example paper:

| | Question | Output |
|---|---|---|
| E1 | Do ALS and GD with deflation recover the truncated SVD? What does stopping early cost? | `fig_data.pdf` (left half), `fig_e1_svd.pdf` |
| E2 | One rank-1 fit: do the measured convergence factors match the theory, for ALS and for GD? Where does GD become unstable? | Table 4.1, `fig_e2_rank1.pdf` |
| E3 | Video: what do warm starts save, and is warm-started ALS faster than the SVD? | `fig_data.pdf` (right half), `fig_e3_video.pdf` |

---

## 0. Conventions (must match the paper)

**Objective and gradient.** `f(u, v) = 0.5 * ||R - u v^T||_F^2`, so

    g_u = ||v||^2 u - R v        g_v = ||u||^2 v - R^T u

If your code uses `||R - u v^T||^2` without the 1/2, the gradient doubles: use half of the paper's step α.

**One sweep** = one iteration of either method = two matrix-vector products (one with R, one with R^T).

    ALS sweep:  u = R v / ||R v||;   w = R^T u;   sigma = ||w||;   v = w / sigma
    GD step:    u_new = u - alpha * g_u;   v_new = v - alpha * g_v     # both from the OLD (u, v)

GD must update u and v **simultaneously** (compute both gradients first). Updating v with the new u is a
different method.

**Term.** ALS: `(sigma, u, v)` with unit u, v. GD: `sigma = ||u|| ||v||`, `u/||u||`, `v/||v||`.

**Deflation.** Simple version: `R -= sigma * outer(u, v)`. Fast version (use it in E3 and for timing):
never form R; with `U, S, Vt` holding the j terms found so far,

    R_j v   = A v   - U @ (S * (Vt @ v))
    R_j^T u = A.T u - Vt.T @ (S * (U.T @ u))

**Stopping.** Stop a term when `||vhat_new - vhat_old|| <= tol` with `vhat = v / ||v||` (ALS: v is already
unit), or after a fixed number of sweeps `s`, or at a cap. Record whether the cap was hit.

**Reference SVD.** `U, S, Vt = np.linalg.svd(A, full_matrices=False)`. Then `sigma_j = S[j-1]`,
`v_j = Vt[j-1]`, optimal error `e_star(k) = sqrt(sum(S[k:]**2) / sum(S**2))`.

**Errors.** Relative error `e(X) = ||A - X||_F / ||A||_F`; excess error `e(X)/e_star(k) - 1`.

**Angle.** For a unit vector x and reference unit vector v_j:

    c = x @ v_j;   tan_theta = norm(x - c * v_j) / abs(c)

(Do not use arccos: it loses all accuracy below about 1e-8. This formula also ignores the sign.)

**Ratios.** `r_j = sigma_{j+1} / sigma_j`; ALS factor `gamma_j = r_j**2`; GD factor with `alpha = eta / sigma_j`:
`rho_GD = 1 - eta * (1 - r_j)` for `0 < eta <= 1`; GD unstable for `eta > 1`.

**Starts** (fixed seeds, `rng = np.random.default_rng(seed)`):
- ALS: `z = rng.standard_normal(m); v0 = R.T @ z; v0 /= norm(v0)`.
- GD, balanced: `u0 = sqrt(s_hat) * x/||x||`, `v0 = sqrt(s_hat) * y/||y||` with Gaussian x, y.

**GD step rule.**
- E2: `alpha = eta / sigma_j` with the exact sigma_j from LAPACK (this tests the theory), `s_hat = sigma_j`.
- E1 and E3 (practical): `alpha = 0.9 / s_hat` with `s_hat = ||A||_F` for term 1 and `s_hat = sigma_{j-1}`
  (the value just computed) for term j >= 2; with warm starts, `s_hat = sigma_j` of the previous frame.
  Expected side effect: term 2 of a natural image is slow, because sigma_2 is much smaller than sigma_1.

**Numbers in the paper.** Two or three significant digits ("no silly digits"); say what was measured on
which machine.

## 1. Unit checks (run these first, 10 minutes)

1. Gradient: compare `g_u, g_v` with central finite differences of f on a random 7 x 5 matrix (error ~1e-8).
2. ALS + deflation on a random 60 x 40 matrix, 10 terms, tol 1e-12: sigma's match `np.linalg.svd` to ~1e-12,
   |U^T U - I| and |V^T V - I| small.
3. GD + deflation on the same matrix with `alpha = 0.9/sigma_j`: same sigma's to ~1e-8.
4. Fast (implicit) deflation gives the same terms as the simple version.

## 2. Data

- **Image**: one grayscale image as float64 in [0, 1]. For example `skimage.data.camera()` (512 x 512; cite
  van der Walt et al. 2014, entry `vdW14` in `references.bib`) or a photo you took yourselves. Avoid
  copyrighted stills.
- **Video**: 30 to 60 consecutive frames of a static-camera clip in grayscale [0, 1]. For example the
  OpenCV sample `vtest.avi` (768 x 576; cite Bradski 2000, entry `Bra00`), or 5 seconds filmed on a phone
  that is not moving. Downsample if runs are slow (e.g. to 480 x 640).
- Fill in the Setup paragraph: m, n, L, source; delete the unused data entries from `references.bib`.

## 3. E1: recovering the SVD of an image

**(a)** ALS and GD, each with deflation, k = 1..100, tol = 1e-6, cap 20000 sweeps per term.
Record `e(X_k)` after each term, `e_star(k)`, sweeps per term, cap hits.

**(b)** k = 30, tol in {1e-1, 1e-2, ..., 1e-8}, both methods. Record total sweeps, excess error at k = 30,
`max|U^T U - I|`, `max|V^T V - I|` (U, V with the unit vectors as columns).

**Predictions** (Section 3, Steps 4-5 and "Inexact terms"):
- `e(X_k) = e_star(k)` up to the tolerance effect, for both methods. Report the largest relative gap and its k.
- Excess error falls like tol^2; orthogonality of the v's degrades like tol (both methods).
- The u's of **ALS** stay orthogonal to ~1e-15 at every tol (the deflation is an exact projection
  (I - u u^T) R). The u's of **GD** lose orthogonality like tol.
- GD needs at least about 2/0.9 = 2.2 times as many sweeps. At equal tol GD also stops farther from the
  answer, because the change per sweep is about (1 - factor) * tan(theta) and GD's factor is closer to 1;
  mention this if the curves are offset.

**Figures.**
- `figures/fig_data.pdf` (shared with E3), five grayscale images in a row, about 6.5 x 1.3 in: the image
  approximated with k = 5 and k = 20 terms (ALS), the original; one video frame and its rank-20 approximation
  by warm-started ALS with s = 2. Report storage `k(m+n+1)/(mn)` for k = 5 and 20.
- `figures/fig_e1_svd.pdf`, two panels, about 6.5 x 2.2 in: (a) e(X_k) against k, log y; SVD as a line, ALS
  circles, GD crosses (every 5th k); (b) log-log against tol: excess error, V-orthogonality and
  U-orthogonality, ALS solid, GD dashed, with reference lines of slope 1 and 2.

## 4. E2: one rank-1 fit, ALS against GD

**(a) Convergence factors.** Terms: j = 1, and the j <= 30 with r_j closest to 0.8 and to 0.98. For each
term, form the **exact** residual `R = A - sum_{i<j} sigma_i u_i v_i^T` from the LAPACK SVD (so the
iteration is tested without deflation errors; its top triplet is (sigma_j, u_j, v_j)).
- 20 starts (seeds 0..19). Run ALS; GD with eta = 0.5 and 0.9 (`alpha = eta / sigma_j`, balanced start of
  norm sqrt(sigma_j)).
- After every sweep record `tan_theta_t` (against v_j) and the excess fit `f - f_star`,
  `f_star = 0.5 * (||R||_F^2 - sigma_j^2)`; stop at tan_theta < 1e-12 or 5000 sweeps.
- Measured factor: `exp(slope)` of a least-squares fit of `log(tan_theta_t)` against t over the sweeps with
  1e-10 <= tan_theta_t <= 1e-3; report the median over the 20 starts.
- Check the ALS bound `tan_theta_t <= gamma_j**t * tan_theta_0` at every sweep (True/False).
- Count runs that reach f_star (excess fit below 1e-10 * sigma_j^2, say): ALS out of 20, GD out of 40.

Predicted values: ALS `r_j**2`, GD `1 - eta*(1 - r_j)`. For r_j = 0.98: ALS about 57 sweeps per decimal
digit, GD with eta = 0.9 about 127.

**(b) Step size.** The r_j ~ 0.8 term; eta in {0.1, 0.2, ..., 1.0, 1.05, 1.1, 1.2}; 5 balanced starts each.
Measured factor as in (a), or "not converged" if the excess fit is above 1e-8 * sigma_j^2 after 5000 sweeps.
For eta = 1.1 also save ||u|| and ||v|| per sweep: they should oscillate.

**Table 4.1** (fill the orange cells): j, r_j, ALS predicted/measured, GD eta = 0.5 predicted/measured,
GD eta = 0.9 predicted/measured, runs at f_star (ALS /20, GD /40).

**Figure** `figures/fig_e2_rank1.pdf`, two panels, about 6.5 x 2.2 in: (a) tan_theta_t against t (log y) for
the three terms (one color each), ALS solid, GD (eta = 0.9) dashed, one typical start each, with thin gray
lines of the predicted slopes; (b) GD factor against eta: measured dots, line `1 - eta*(1 - r_j)`, dashed
horizontal line at `r_j**2` (ALS), shaded region eta > 1.

## 5. E3: video with warm starts

Four variants, all with implicit deflation, k = 20: ALS cold, ALS warm, GD cold, GD warm.
Cold: random start for every term of every frame. Warm: term j of frame l starts from term j of frame l-1
(ALS: its v_j; GD: `(sqrt(sigma_j) u_j, sqrt(sigma_j) v_j)` with `alpha = 0.9 / sigma_j` of frame l-1).

**(a)** Run each term to tol = 1e-3 and to 1e-5 (cap 3000 sweeps per term). For each frame l >= 2 and
term j record the sweeps and `tan_theta_0` of the start against that frame's own v_j (LAPACK SVD of the
frame). Predicted saving per term: ALS `log(tan0_cold / tan0_warm) / log(1/gamma_j)` (gamma_j from that
frame); GD the same with `log(1/rho_GD)`. Report the mean sweeps per term (cold, warm) at both tolerances
and the median saving, measured against predicted. Prediction: the same saving at both tolerances; most
for the leading terms (static background).

**(b)** Fixed s in {1, 2, 3, 5} sweeps per term: mean excess error over frames 2..L for the four variants.
Prediction: warm < cold and ALS < GD at every s.

**(c) Timing**, k in {5, 10, 20, 40}, median time per frame over frames 2..L, decomposition only (no I/O):
- full SVD: `np.linalg.svd(A, full_matrices=False)`, then keep k terms;
- truncated SVD: `scipy.sparse.linalg.svds(A, k=k)`;
- randomized SVD (your own, Halko-Martinsson-Tropp Alg. 4.4 + 5.1, q = 2, p = 10):
  `Q = qr(A @ Omega)`; repeat q times: `Q = qr(A.T @ Q)`, `Q = qr(A @ Q)`; `B = Q.T @ A`; `svd(B)`;
- ALS warm with s = 2; GD warm with s = 2 (or the s at which its excess error matches ALS's; say which).
Also record each method's mean excess error. Use **one thread**: set `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` before importing NumPy (or use `threadpoolctl`). Report the
processor, NumPy version and BLAS (`np.show_config()`).
Prediction: ALS and GD times grow linearly in k (about 4*s*m*n*k flops); the full SVD's does not depend on k;
warm ALS beats the full SVD when s*k << min(m, n); the randomized SVD is the strongest competitor.

**Figure** `figures/fig_e3_video.pdf`, three panels, about 6.5 x 2.2 in: (a) sweeps per term (tol 1e-3)
against j, cold open markers, warm filled, ALS circles, GD triangles, predicted saving as a line;
(b) excess error against s (log y), four variants; (c) time per frame against k (log-log), five methods.

## 6. Figure style

- Vector PDF, full text width (6.5 in), one row of panels about 2.2 in tall, e.g. `figsize=(6.5, 2.2)`.
- Fonts at least 8 pt at final size; axis labels; panel letters (a), (b), (c); no titles (the caption
  says what the figure shows).
- Same colors everywhere: one color for ALS, one for GD, gray/black for the SVD baselines.
- Save to `figures/` with exactly the file names above; the paper picks them up automatically.

## 7. Send back for the paper

- Data description (m, n, L, source) and machine (processor, NumPy, BLAS, one thread).
- E1: largest gap e(X_k) vs e_star and where; slopes in (b); U-orthogonality of ALS and GD; total sweeps
  of GD vs ALS at tol 1e-6; cap hits.
- E2: the Table 4.1 numbers; bound held (yes/no); largest eta that converged.
- E3: mean sweeps per term cold/warm at both tols, median saving measured vs predicted; excess errors at
  s = 1, 2; time per frame at k = 5 and 40 for the five methods with their excess errors.
- The four figure files.

## 8. Pitfalls

- Signs: singular vectors are defined up to sign; the tan formula above handles it. Never compare
  vectors entrywise without aligning signs.
- E2 uses the exact residual from LAPACK, not the residual of your own computed terms.
- Timing: exclude loading and the first (warm-up) frame; time only the decomposition; use implicit
  deflation (forming R explicitly costs an extra m*n per term).
- Optional if time allows (not in the paper yet): start GD with `||u0||/||v0|| = beta` and
  `||u0|| * ||v0|| = sigma_j`, step `alpha = 1.8 / (||u0||^2 + ||v0||^2)`. GD should slow down roughly like
  beta^2 as beta grows, while ALS does not notice beta (see "Imbalance" in Section 3).
