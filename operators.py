from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pywt
import scipy.fft as fft
from scipy.signal import convolve


class LinearOperator:
    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def shape(self):
        raise NotImplementedError


@dataclass
class MatrixOperator(LinearOperator):
    A: np.ndarray
    track_calls: bool = True

    def __post_init__(self):
        self.forward_calls = 0
        self.adjoint_calls = 0
        self._spectral_norm_cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.forward_calls += 1
        return self.A @ x

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.forward_calls += X.shape[0]
        return X @ self.A.T

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.adjoint_calls += 1
        return self.A.T @ y

    @property
    def shape(self):
        return self.A.shape

    def reset_counters(self) -> None:
        self.forward_calls = 0
        self.adjoint_calls = 0

    def spectral_norm_estimate(self) -> float:
        if self._spectral_norm_cache is None:
            self._spectral_norm_cache = float(np.linalg.norm(self.A, ord=2))
        return self._spectral_norm_cache


class CSMRIWaveletOperator(LinearOperator):
    """CS-MRI operator using normalized nonredundant real Fourier coordinates.

    ``mask`` uses unshifted FFT indices and must be closed under the
    conjugation map ``(i, j) -> (-i mod H, -j mod W)``. Each self-conjugate
    frequency contributes its real part, while each remaining conjugate pair
    contributes ``sqrt(2) * real`` and ``sqrt(2) * imag`` for one
    deterministic representative. With an orthonormal wavelet this gives
    orthonormal rows.
    """

    def __init__(
        self,
        mask: np.ndarray,
        wavelet_name: str = "db4",
        img_shape: Tuple[int, int] = (256, 256),
    ):
        self.mask = np.asarray(mask, dtype=bool)
        self.wavelet_name = wavelet_name
        self.img_shape = tuple(img_shape)
        self.track_calls = True
        self.forward_calls = 0
        self.adjoint_calls = 0

        if self.mask.shape != self.img_shape:
            raise ValueError(
                f"mask shape {self.mask.shape} does not match image shape "
                f"{self.img_shape}"
            )
        if self.mask.ndim != 2:
            raise ValueError("CS-MRI mask must be two-dimensional")

        (
            self.self_indices,
            self.pair_representatives,
            self.pair_partners,
        ) = self._decompose_conjugate_orbits()
        self.self_conjugate_count = int(len(self.self_indices))
        self.conjugate_pair_count = int(len(self.pair_representatives))
        self.complex_mask_points = int(np.sum(self.mask))
        self.m_real = self.self_conjugate_count + 2 * self.conjugate_pair_count
        if self.m_real != self.complex_mask_points:
            raise RuntimeError("Conjugate orbit decomposition does not cover the mask")

        dummy_img = np.zeros(self.img_shape)
        coeffs = pywt.wavedec2(dummy_img, self.wavelet_name, mode="periodization")
        arr, self.coeff_slices = pywt.coeffs_to_array(coeffs)

        self.coeff_shape = arr.shape
        self.n = int(np.prod(self.coeff_shape))
        self.m = self.m_real

    @staticmethod
    def _as_index_array(indices) -> np.ndarray:
        if not indices:
            return np.empty((0, 2), dtype=int)
        return np.asarray(indices, dtype=int).reshape(-1, 2)

    @staticmethod
    def _index_tuple(indices: np.ndarray):
        return indices[:, 0], indices[:, 1]

    def _decompose_conjugate_orbits(self):
        height, width = self.img_shape
        selected = {tuple(index) for index in np.argwhere(self.mask)}
        visited = set()
        self_indices = []
        pair_representatives = []
        pair_partners = []

        for index in sorted(selected):
            if index in visited:
                continue
            i, j = index
            partner = ((-i) % height, (-j) % width)
            if partner not in selected:
                raise ValueError(
                    "CS-MRI mask is not conjugate symmetric: "
                    f"{index} is missing partner {partner}"
                )

            if partner == index:
                self_indices.append(index)
                visited.add(index)
            else:
                pair_representatives.append(index)
                pair_partners.append(partner)
                visited.add(index)
                visited.add(partner)

        if visited != selected:
            raise RuntimeError("Conjugate orbit decomposition did not cover the mask")

        return (
            self._as_index_array(self_indices),
            self._as_index_array(pair_representatives),
            self._as_index_array(pair_partners),
        )

    def _array_to_img(self, x_flat: np.ndarray) -> np.ndarray:
        coeffs = pywt.array_to_coeffs(
            x_flat.reshape(self.coeff_shape),
            self.coeff_slices,
            output_format="wavedec2",
        )
        return pywt.waverec2(coeffs, self.wavelet_name, mode="periodization")

    def _img_to_array(self, img: np.ndarray) -> np.ndarray:
        coeffs = pywt.wavedec2(img, self.wavelet_name, mode="periodization")
        arr, _ = pywt.coeffs_to_array(coeffs)
        return arr.flatten()

    def forward(self, x_flat: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.forward_calls += 1

        img = self._array_to_img(x_flat)
        kspace = fft.fft2(img, norm="ortho")
        self_values = kspace[self._index_tuple(self.self_indices)].real
        pair_values = kspace[self._index_tuple(self.pair_representatives)]
        return np.concatenate(
            [
                self_values,
                np.sqrt(2.0) * pair_values.real,
                np.sqrt(2.0) * pair_values.imag,
            ]
        )

    def forward_batch(self, X_flat: np.ndarray) -> np.ndarray:
        B = X_flat.shape[0]
        if self.track_calls:
            self.forward_calls += B

        imgs = np.zeros((B, self.img_shape[0], self.img_shape[1]))
        for i in range(B):
            imgs[i] = self._array_to_img(X_flat[i])

        kspaces = fft.fft2(
            imgs,
            axes=(-2, -1),
            norm="ortho",
        )
        self_rows, self_cols = self._index_tuple(self.self_indices)
        pair_rows, pair_cols = self._index_tuple(self.pair_representatives)
        self_values = kspaces[:, self_rows, self_cols].real
        pair_values = kspaces[:, pair_rows, pair_cols]
        return np.concatenate(
            [
                self_values,
                np.sqrt(2.0) * pair_values.real,
                np.sqrt(2.0) * pair_values.imag,
            ],
            axis=-1,
        )

    def adjoint(self, y_real: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.adjoint_calls += 1

        y_real = np.asarray(y_real, dtype=float)
        if y_real.shape != (self.m_real,):
            raise ValueError(
                f"adjoint input must have shape ({self.m_real},), "
                f"got {y_real.shape}"
            )

        self_end = self.self_conjugate_count
        pair_end = self_end + self.conjugate_pair_count
        y_self = y_real[:self_end]
        y_pair_re = y_real[self_end:pair_end]
        y_pair_im = y_real[pair_end:]

        kspace = np.zeros(self.img_shape, dtype=np.complex128)
        kspace[self._index_tuple(self.self_indices)] = y_self
        pair_values = (y_pair_re + 1j * y_pair_im) / np.sqrt(2.0)
        kspace[self._index_tuple(self.pair_representatives)] = pair_values
        kspace[self._index_tuple(self.pair_partners)] = np.conjugate(pair_values)

        img = fft.ifft2(kspace, norm="ortho").real
        return self._img_to_array(img)

    @property
    def shape(self):
        return (self.m_real, self.n)

    def reset_counters(self) -> None:
        self.forward_calls = 0
        self.adjoint_calls = 0

    def spectral_norm_estimate(self) -> float:
        return 1.0


class Convolution1DOperator(LinearOperator):
    def __init__(self, kernel: np.ndarray, n: int, track_calls: bool = True):
        self.kernel = np.asarray(kernel, dtype=float)
        self.n = int(n)
        self.m = int(n)
        self.track_calls = track_calls
        self.forward_calls = 0
        self.adjoint_calls = 0
        self.kernel_flip = self.kernel[::-1].copy()
        self._spectral_norm_cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.forward_calls += 1
        return convolve(x, self.kernel, mode="same")

    def forward_batch(self, X: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.forward_calls += X.shape[0]
        return convolve(X, self.kernel[None, :], mode="same")

    def adjoint(self, y: np.ndarray) -> np.ndarray:
        if self.track_calls:
            self.adjoint_calls += 1
        return convolve(y, self.kernel_flip, mode="same")

    @property
    def shape(self):
        return (self.m, self.n)

    def reset_counters(self) -> None:
        self.forward_calls = 0
        self.adjoint_calls = 0

    def spectral_norm_estimate(self) -> float:
        if self._spectral_norm_cache is None:
            self._spectral_norm_cache = float(
                np.max(np.abs(np.fft.fft(self.kernel, n=self.n)))
            )
        return self._spectral_norm_cache
