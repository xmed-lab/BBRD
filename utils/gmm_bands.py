"""
GMM-based brightness-band edge computation for BBRD.

Fits a 1-D GMM to training-set luminance values and selects the number of bands
K by BIC, placing band boundaries at the valleys between adjacent components.
"""

import numpy as np

try:
    from sklearn.mixture import GaussianMixture
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


BIC_SUBSAMPLE = 500_000


class _SimpleGMM1D:
    """Fallback 1D GMM when sklearn not available."""
    def __init__(self, n_components, n_init=3, random_state=42):
        self.n_components, self.n_init, self.random_state = n_components, n_init, random_state
        self.weights_ = self.means_ = self.covariances_ = None

    def fit(self, X):
        X = np.asarray(X).reshape(-1, 1).astype(np.float64)
        np.random.seed(self.random_state)
        best_ll, best_w, best_mu, best_var = -np.inf, None, None, None
        for _ in range(self.n_init):
            w, mu, var = np.ones(self.n_components)/self.n_components, np.sort(X[np.random.permutation(len(X))[:self.n_components], 0]), np.ones(self.n_components)*0.01
            for _ in range(100):
                lp = np.array([np.log(w[k]+1e-10)-0.5*np.log(var[k]+1e-10)-0.5*(X[:,0]-mu[k])**2/(var[k]+1e-10) for k in range(self.n_components)]).T
                lp -= lp.max(1, keepdims=True)
                r = np.exp(lp) / np.exp(lp).sum(1, keepdims=True)
                nk = r.sum(0)+1e-10
                w, mu = nk/len(X), (r.T@X[:,0])/nk
                var = np.clip(np.array([(r[:,k]*(X[:,0]-mu[k])**2).sum()/nk[k] for k in range(self.n_components)]), 1e-6, 1)
            ll = np.log(sum(w[k]*np.exp(-0.5*(X[:,0]-mu[k])**2/(var[k]+1e-10))/np.sqrt(2*np.pi*(var[k]+1e-10)) for k in range(self.n_components))+1e-10).sum()
            if ll > best_ll:
                best_ll, best_w, best_mu, best_var = ll, w.copy(), mu.copy(), var.copy()
        self.weights_, self.means_ = best_w, best_mu.reshape(-1, 1)
        self.covariances_ = np.array([[v] for v in best_var])
        return self

    def bic(self, X):
        X = np.asarray(X).reshape(-1, 1)
        ll = sum(np.log(sum(self.weights_[k]*np.exp(-0.5*(X[i,0]-self.means_[k,0])**2/(self.covariances_[k,0]+1e-10))/np.sqrt(2*np.pi*(self.covariances_[k,0]+1e-10)) for k in range(self.n_components))+1e-10) for i in range(len(X)))
        return -2*ll + (3*self.n_components-1)*np.log(len(X))

    def predict_proba(self, X):
        X = np.asarray(X).reshape(-1, 1)
        r = np.array([self.weights_[k]*np.exp(-0.5*(X[:,0]-self.means_[k,0])**2/(self.covariances_[k,0]+1e-10))/np.sqrt(2*np.pi*(self.covariances_[k,0]+1e-10)) for k in range(self.n_components)]).T
        return r/r.sum(1, keepdims=True)


def fit_gmm_bic(intensities, k_range=(3, 9), n_init=5, random_state=42):
    X = intensities.reshape(-1, 1).astype(np.float64)
    if len(X) > BIC_SUBSAMPLE:
        bic_idx = np.random.RandomState(random_state).choice(len(X), BIC_SUBSAMPLE, replace=False)
        X_fit = X[bic_idx]  # fit on subsample for speed (3M -> 500k)
        X_bic = X_fit
    else:
        X_fit = X
        X_bic = X
    k_min, k_max = k_range
    best_bic, best_gmm, best_k = np.inf, None, k_min
    for k in range(k_min, k_max):
        if HAS_SKLEARN:
            gmm = GaussianMixture(n_components=k, covariance_type='full', n_init=n_init, random_state=random_state)
            gmm.fit(X_fit)
            bic = gmm.bic(X_bic)
        else:
            gmm = _SimpleGMM1D(n_components=k, n_init=n_init, random_state=random_state)
            gmm.fit(X_fit)
            bic = gmm.bic(X_bic)
        if bic < best_bic:
            best_bic, best_gmm, best_k = bic, gmm, k
    return best_gmm, best_k


def compute_boundaries_grid(gmm, n_bins=8192):
    I_grid = np.linspace(0, 1, n_bins).reshape(-1, 1)
    resp = gmm.predict_proba(I_grid)
    means_flat = gmm.means_.flatten()
    sorted_idx = np.argsort(means_flat)
    boundaries = []
    for i in range(len(sorted_idx) - 1):
        k, k1 = sorted_idx[i], sorted_idx[i + 1]
        diff = resp[:, k] - resp[:, k1]
        sign_changes = np.where(np.diff(np.sign(diff)))[0]
        mu_k, mu_k1 = means_flat[k], means_flat[k1]
        lo, hi = min(mu_k, mu_k1), max(mu_k, mu_k1)
        if len(sign_changes) > 0:
            candidates = [I_grid[j, 0] for j in sign_changes if lo <= I_grid[j, 0] <= hi]
            b = candidates[len(candidates) // 2] if candidates else I_grid[sign_changes[0], 0]
        else:
            b = (mu_k + mu_k1) / 2
        boundaries.append(float(np.clip(b, 0, 1)))
    return np.sort(boundaries)


def merge_sparse_bands(edges, intensities, min_frac=0.01):
    edges_list = list(np.sort(edges))
    def get_fracs(edg):
        ef = np.concatenate([[0.0], np.sort(edg), [1.01]])
        return [np.mean((intensities >= ef[i]) & (intensities < ef[i + 1])) for i in range(len(ef) - 1)]
    fracs = get_fracs(edges_list)
    while len(fracs) > 2:
        min_idx = np.argmin(fracs)
        if fracs[min_idx] >= min_frac:
            break
        if min_idx == 0:
            edges_list.pop(0)
        elif min_idx == len(fracs) - 1:
            edges_list.pop(-1)
        else:
            if fracs[min_idx - 1] >= fracs[min_idx + 1]:
                edges_list.pop(min_idx - 1)
            else:
                edges_list.pop(min_idx)
        fracs = get_fracs(edges_list)
    return np.array(edges_list) if edges_list else np.array([0.5])


def compute_gmm_edges_from_loader(
    loader,
    in_channels=3,
    kernel=7,
    max_pixels=3_000_000,
    max_per_image=10_000,
    k_range=(3, 9),
    k_fixed=None,
    k_max=None,
    min_frac=0.06,
    random_state=42,
):
    """
    Collect intensities from DataLoader, fit GMM, return (n_bands, edges_tensor).
    edges_tensor: [0, e1, e2, ..., e_{n-1}, 1.01] for n bands.
    k_fixed: if set, fit GMM with exactly K=k_fixed components (no BIC). Data-driven edges, fixed band count.
    k_max: if set (and k_fixed None), cap BIC to K in [3, k_max] so BIC chooses from 3..k_max.
    """
    import torch
    import torch.nn.functional as F

    def to_gray(x):
        if x.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
            return (x * w.view(1, 3, 1, 1)).sum(dim=1)
        return x.squeeze(1)

    all_I = []
    total = 0
    for batch in loader:
        clean = batch['clean']
        gray = to_gray(clean)
        if gray.dim() == 2:
            gray = gray.unsqueeze(0).unsqueeze(0)
        elif gray.dim() == 3:
            gray = gray.unsqueeze(1)
        pad = kernel // 2
        padded = F.pad(gray, [pad] * 4, mode='reflect')
        I = F.avg_pool2d(padded, kernel, stride=1).clamp(0, 1)
        flat = I.detach().cpu().numpy().flatten()
        n = len(flat)
        if n > max_per_image:
            idx = np.random.RandomState(random_state).choice(n, max_per_image, replace=False)
            flat = flat[idx]
        all_I.append(flat)
        total += len(flat)
        if total >= max_pixels:
            break
    intensities = np.concatenate(all_I)[:max_pixels]

    if k_fixed is not None:
        k_star = k_fixed
        X = intensities.reshape(-1, 1).astype(np.float64)
        if len(X) > BIC_SUBSAMPLE:
            idx = np.random.RandomState(random_state).choice(len(X), BIC_SUBSAMPLE, replace=False)
            X = X[idx]
        if HAS_SKLEARN:
            gmm = GaussianMixture(n_components=k_star, covariance_type='full', n_init=5, random_state=random_state)
            gmm.fit(X)
        else:
            gmm = _SimpleGMM1D(n_components=k_star, n_init=5, random_state=random_state)
            gmm.fit(X)
    else:
        _k_range = k_range
        if k_max is not None:
            _k_range = (3, min(k_max + 1, k_range[1]))  # BIC chooses from 3..k_max
        gmm, k_star = fit_gmm_bic(intensities, k_range=_k_range, random_state=random_state)
    edges = compute_boundaries_grid(gmm)
    if k_fixed is None:
        edges = merge_sparse_bands(edges, intensities, min_frac=min_frac)
    edges_full = np.concatenate([[0.0], edges, [1.01]])
    return len(edges_full) - 1, torch.tensor(edges_full, dtype=torch.float32)


def compute_quantile_within_gmm_edges_from_loader(
    loader,
    in_channels=3,
    kernel=7,
    max_pixels=3_000_000,
    max_per_image=10_000,
    k_fixed=5,
    n_sub_bands=2,
    random_state=42,
):
    """
    Quantile-within-GMM: GMM coarse bands -> quantile sub-division within each.
    Used for PolyU, whose brightness is heavily skewed toward bright values.
    Returns (n_bands, edges_tensor).
    """
    import torch
    import torch.nn.functional as F

    n_gmm, edges_gmm = compute_gmm_edges_from_loader(
        loader,
        in_channels=in_channels,
        kernel=kernel,
        max_pixels=max_pixels,
        max_per_image=max_per_image,
        k_fixed=k_fixed,
        random_state=random_state,
    )

    def to_gray(x):
        if x.shape[1] == 3:
            w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
            return (x * w.view(1, 3, 1, 1)).sum(dim=1)
        return x.squeeze(1)

    all_brightness = []
    total = 0
    for batch in loader:
        clean = batch['clean']
        gray = to_gray(clean)
        if gray.dim() == 2:
            gray = gray.unsqueeze(0).unsqueeze(0)
        elif gray.dim() == 3:
            gray = gray.unsqueeze(1)
        pad = kernel // 2
        padded = F.pad(gray, [pad] * 4, mode='reflect')
        bright = F.avg_pool2d(padded, kernel, stride=1).clamp(0, 1)
        flat = bright.detach().cpu().numpy().flatten()
        n = len(flat)
        if n > max_per_image:
            idx = np.random.RandomState(random_state).choice(n, max_per_image, replace=False)
            flat = flat[idx]
        all_brightness.append(flat)
        total += len(flat)
        if total >= max_pixels:
            break
    flat = np.concatenate(all_brightness)[:max_pixels]
    valid = flat[flat > 0.01]
    if len(valid) < 100:
        valid = flat
    if len(valid) > 5_000_000:
        valid = valid[np.random.RandomState(random_state).permutation(len(valid))[:5_000_000]]

    edges_gmm_np = edges_gmm.cpu().numpy()
    valid_np = valid
    sub_edges_list = []
    for k in range(n_gmm):
        lo, hi = float(edges_gmm_np[k]), float(edges_gmm_np[k + 1])
        mask = (valid_np >= lo) & (valid_np < hi)
        pixels_in_band = valid_np[mask]
        if len(pixels_in_band) < 50 or n_sub_bands == 1:
            sub_edges_list.extend([lo, hi])
        else:
            q_vals = np.linspace(0, 1, n_sub_bands + 1)[1:-1]
            sub_b = np.quantile(pixels_in_band, q_vals)
            sub_edges_list.append(lo)
            sub_edges_list.extend(sub_b.tolist())
            sub_edges_list.append(hi)
    edges_final = np.array(sorted(set(sub_edges_list)), dtype=np.float32)
    if len(edges_final) < 2:
        edges_final = edges_gmm_np
    edges_tensor = torch.tensor(edges_final, dtype=torch.float32)
    return len(edges_final) - 1, edges_tensor
