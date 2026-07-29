# problems.py
from typing import Dict, Tuple

import numpy as np

from operators import MatrixOperator


def generate_sparse_signal(n: int, s: int, dist: str = "gaussian") -> np.ndarray:
    x = np.zeros(n)
    support = np.random.choice(n, size=s, replace=False)

    if dist == "gaussian":
        x[support] = np.random.randn(s)
    elif dist == "pm1":
        x[support] = np.random.choice([-1.0, 1.0], size=s)
    else:
        raise ValueError(f"Unknown signal distribution: {dist}")

    return x


def generate_sensing_matrix(
    m: int,
    n: int,
    dist: str = "gaussian",
    normalize_columns: bool = True,
) -> np.ndarray:
    if dist != "gaussian":
        raise ValueError(f"Unknown matrix distribution: {dist}")

    A = np.random.randn(m, n) / np.sqrt(m)

    if normalize_columns:
        col_norms = np.linalg.norm(A, axis=0)
        col_norms = np.maximum(col_norms, 1e-12)
        A = A / col_norms

    return A


def make_measurement(
    A: np.ndarray,
    x_true: np.ndarray,
    noise_sigma: float = None,
    snr_db: float = None,
) -> np.ndarray:
    signal = A @ x_true

    if noise_sigma is not None:
        if noise_sigma > 0:
            signal = signal + noise_sigma * np.random.randn(A.shape[0])
        return signal

    if snr_db is not None:
        signal_power = np.mean(signal ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise_sigma_snr = np.sqrt(noise_power)
        noise = noise_sigma_snr * np.random.randn(A.shape[0])
        return signal + noise

    return signal

def generate_sparse_signal_separated(
    n: int,
    s: int,
    min_separation: int = 8,
    margin: int = 0,
    dist: str = "pm1",
) -> np.ndarray:
    x = np.zeros(n)

    available = list(range(margin, n - margin))
    support = []

    while len(support) < s:
        if len(available) == 0:
            raise ValueError("Cannot place all spikes with the requested separation.")
        idx = np.random.choice(available)
        support.append(idx)

        # remove points too close to idx
        available = [j for j in available if abs(j - idx) >= min_separation]

    support = np.array(sorted(support), dtype=int)

    if dist == "pm1":
        x[support] = np.random.choice([-1.0, 1.0], size=s)
    elif dist == "gaussian":
        vals = np.random.randn(s)
        vals = np.sign(vals) * np.maximum(np.abs(vals), 0.8)  # avoid tiny spikes
        x[support] = vals
    else:
        raise ValueError(f"Unknown dist: {dist}")

    return x

def build_sparse_recovery_problem(cfg) -> Dict:
    A = generate_sensing_matrix(
        m=cfg.m,
        n=cfg.n,
        dist=cfg.matrix_dist,
        normalize_columns=cfg.normalize_columns,
    )
    x_true = generate_sparse_signal_separated(
        n=cfg.n,
        s=cfg.s,
        min_separation=getattr(cfg, "min_separation", 8),
        margin=getattr(cfg, "margin", 0),
        dist=cfg.signal_dist,
    )
    b = make_measurement(
    A,
    x_true,
    noise_sigma=cfg.noise_sigma,
    snr_db=getattr(cfg, "snr_db", None),
    )

    operator = MatrixOperator(A)

    return {
        "A": A,
        "operator": operator,
        "x_true": x_true,
        "b": b,
        "m": cfg.m,
        "n": cfg.n,
        "s": cfg.s,
    }


##

from skimage.data import shepp_logan_phantom
from skimage.transform import resize

# problems.py
from skimage.data import shepp_logan_phantom
from skimage.transform import resize, rotate

def load_csmri_phantom(phantom_name: str, img_size: int) -> np.ndarray:
    base = shepp_logan_phantom()
    base = resize(base, (img_size, img_size), anti_aliasing=True)

    if phantom_name == "shepp_logan":
        img = base
    elif phantom_name == "shepp_logan_rot15":
        img = rotate(base, angle=15, resize=False, preserve_range=True)
    elif phantom_name == "shepp_logan_rot30":
        img = rotate(base, angle=30, resize=False, preserve_range=True)
    else:
        raise ValueError(f"Unknown phantom_name: {phantom_name}")

    img = np.clip(img, 0.0, 1.0)
    return img


def is_conjugate_symmetric_mask(mask: np.ndarray) -> bool:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        return False
    height, width = mask.shape
    rows, cols = np.indices(mask.shape)
    return bool(np.array_equal(mask, mask[(-rows) % height, (-cols) % width]))


def generate_radial_mask(shape, rays=30):
    """Generate an unshifted, explicitly conjugate-symmetric radial mask."""
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must contain two positive dimensions")
    if rays <= 0:
        raise ValueError("rays must be positive")

    mask_shifted = np.zeros(shape, dtype=bool)
    center = (shape[0] // 2, shape[1] // 2)
    for angle in np.linspace(0, np.pi, rays, endpoint=False):
        for r in range(-max(shape), max(shape)):
            x = int(np.rint(center[0] + r * np.cos(angle)))
            y = int(np.rint(center[1] + r * np.sin(angle)))
            if 0 <= x < shape[0] and 0 <= y < shape[1]:
                mask_shifted[x, y] = True

    mask = np.fft.ifftshift(mask_shifted)
    height, width = shape
    for i, j in np.argwhere(mask.copy()):
        mask[(-i) % height, (-j) % width] = True

    if not is_conjugate_symmetric_mask(mask):
        raise RuntimeError("Failed to construct a conjugate-symmetric radial mask")
    return mask


def _relative_scalar_error(lhs: float, rhs: float) -> float:
    return float(abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs)))


def compute_csmri_diagnostics(operator, b: np.ndarray, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(operator.shape[1])
    y = rng.standard_normal(operator.shape[0])

    ax = operator.forward(x)
    aty = operator.adjoint(y)
    adjoint_relative_error = _relative_scalar_error(
        float(np.dot(ax, y)),
        float(np.dot(x, aty)),
    )
    row_isometry_relative_error = float(
        np.linalg.norm(operator.forward(aty) - y)
        / max(1.0, np.linalg.norm(y))
    )
    consistency_relative_residual = float(
        np.linalg.norm(operator.forward(operator.adjoint(b)) - b)
        / max(1.0, np.linalg.norm(b))
    )

    return {
        "adjoint_relative_error": adjoint_relative_error,
        "row_isometry_relative_error": row_isometry_relative_error,
        "consistency_relative_residual": consistency_relative_residual,
    }


def build_csmri_problem(cfg) -> Dict:
    from operators import CSMRIWaveletOperator

    img_true = load_csmri_phantom(
        phantom_name=getattr(cfg, "phantom_name", "shepp_logan"),
        img_size=cfg.img_size,
    )

    mask = generate_radial_mask((cfg.img_size, cfg.img_size), rays=cfg.rays)
    operator = CSMRIWaveletOperator(
        mask,
        wavelet_name=cfg.wavelet,
        img_shape=img_true.shape,
    )
    x_true = operator._img_to_array(img_true)

    b_exact = operator.forward(x_true)
    noise = np.zeros_like(b_exact)
    noise_normalization = "none"
    noise_sigma = getattr(cfg, "noise_sigma", None)
    if noise_sigma is not None:
        if noise_sigma < 0:
            raise ValueError("noise_sigma must be nonnegative")
        if noise_sigma > 0:
            noise = noise_sigma * np.random.randn(operator.shape[0])
            noise_normalization = "fixed_coordinate_std"
    elif getattr(cfg, "snr_db", None) is not None:
        raw_noise = np.random.randn(operator.shape[0])
        raw_noise_norm = np.linalg.norm(raw_noise)
        if raw_noise_norm == 0.0:
            raise RuntimeError("Cannot normalize a zero Gaussian noise realization")
        noise_norm = np.linalg.norm(b_exact) * 10.0 ** (-cfg.snr_db / 20.0)
        noise = noise_norm * raw_noise / raw_noise_norm
        noise_normalization = "exact_realized_snr"

    b = b_exact + noise
    if np.linalg.norm(noise) == 0.0:
        realized_snr_db = None
    else:
        realized_snr_db = float(
            20.0 * np.log10(np.linalg.norm(b_exact) / np.linalg.norm(noise))
        )

    diagnostics = compute_csmri_diagnostics(
        operator,
        b,
        seed=getattr(cfg, "seed", 0) + 10_000,
    )
    operator.reset_counters()

    return {
        "operator": operator,
        "x_true": x_true,
        "img_true": img_true,
        "b": b,
        "b_exact": b_exact,
        "noise": noise,
        "n": len(x_true),
        "m_real": operator.m_real,
        "complex_mask_points": operator.complex_mask_points,
        "self_conjugate_count": operator.self_conjugate_count,
        "conjugate_pair_count": operator.conjugate_pair_count,
        "sampling_ratio_real": float(operator.m_real / len(x_true)),
        "mask_is_conjugate_symmetric": is_conjugate_symmetric_mask(mask),
        "realized_snr_db": realized_snr_db,
        "is_noiseless": realized_snr_db is None,
        "f_star": 0.0,
        "f_star_basis": "full_row_rank / row_isometry",
        "fourier_representation": "nonredundant_real_orthonormal",
        "conjugate_symmetric_mask": True,
        "noise_coordinates": "independent_real_fourier",
        "noise_normalization": noise_normalization,
        "mask": mask,
        **diagnostics,
    }
    
def generate_gaussian_kernel_1d(kernel_size: int, sigma: float) -> np.ndarray:
    assert kernel_size % 2 == 1, "kernel_size should be odd"
    radius = kernel_size // 2
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= np.sum(kernel)
    return kernel


def make_measurement_from_operator(
    operator,
    x_true: np.ndarray,
    noise_sigma: float = None,
    snr_db: float = None,
) -> np.ndarray:
    signal = operator.forward(x_true)

    if noise_sigma is not None:
        if noise_sigma > 0:
            signal = signal + noise_sigma * np.random.randn(signal.shape[0])
        return signal

    if snr_db is not None:
        signal_power = np.mean(signal ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10.0))
        noise_sigma_snr = np.sqrt(noise_power)
        noise = noise_sigma_snr * np.random.randn(signal.shape[0])
        return signal + noise

    return signal


def build_deconv1d_problem(cfg) -> Dict:
    from operators import Convolution1DOperator

    x_true = generate_sparse_signal(cfg.n, cfg.s, dist=cfg.signal_dist)

    kernel = generate_gaussian_kernel_1d(
        kernel_size=cfg.kernel_size,
        sigma=cfg.blur_sigma,
    )

    operator = Convolution1DOperator(kernel=kernel, n=cfg.n)

    b = make_measurement_from_operator(
        operator,
        x_true,
        noise_sigma=getattr(cfg, "noise_sigma", None),
        snr_db=getattr(cfg, "snr_db", None),
    )

    return {
        "operator": operator,
        "x_true": x_true,
        "b": b,
        "n": cfg.n,
        "s": cfg.s,
        "kernel": kernel,
    }
    
