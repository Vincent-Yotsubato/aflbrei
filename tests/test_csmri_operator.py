import unittest
from types import SimpleNamespace

import numpy as np

from config import get_experiment_config
from operators import CSMRIWaveletOperator
from problems import (
    build_csmri_problem,
    generate_radial_mask,
    is_conjugate_symmetric_mask,
)


def make_operator(size=16, rays=5):
    mask = generate_radial_mask((size, size), rays=rays)
    return CSMRIWaveletOperator(
        mask,
        wavelet_name="haar",
        img_shape=(size, size),
    )


def index_set(indices):
    return {tuple(index) for index in np.asarray(indices)}


def relative_inner_product_error(lhs, rhs):
    return abs(lhs - rhs) / max(1.0, abs(lhs), abs(rhs))


class CSMRIOperatorTests(unittest.TestCase):
    def test_csmri_experiment_configs_use_corrected_primary_setting(self):
        compare = get_experiment_config("csmri_compare")
        sampling = get_experiment_config("csmri_sampling_sweep")
        noise = get_experiment_config("csmri_noise_sweep")

        self.assertEqual(compare.problem.rays, 51)
        self.assertEqual(compare.AFLBreI.lam, 2.0)
        self.assertEqual(compare.oracle.lam, 2.0)
        self.assertEqual(sampling.csmri_sweep.rays_list, (24, 30, 40, 51))
        self.assertEqual(sampling.AFLBreI.lam, 2.0)
        self.assertEqual(sampling.oracle.lam, 2.0)
        self.assertEqual(noise.problem.rays, 51)
        self.assertEqual(noise.AFLBreI.lam, 2.0)
        self.assertEqual(noise.oracle.lam, 2.0)

    def test_radial_mask_is_conjugate_symmetric(self):
        mask = generate_radial_mask((16, 16), rays=5)
        self.assertTrue(is_conjugate_symmetric_mask(mask))

        height, width = mask.shape
        for i, j in np.argwhere(mask):
            self.assertTrue(mask[(-i) % height, (-j) % width])

    def test_conjugate_orbits_are_disjoint_and_cover_mask(self):
        operator = make_operator()
        selected = index_set(np.argwhere(operator.mask))
        self_indices = index_set(operator.self_indices)
        representatives = index_set(operator.pair_representatives)
        partners = index_set(operator.pair_partners)

        self.assertTrue(self_indices.isdisjoint(representatives))
        self.assertTrue(self_indices.isdisjoint(partners))
        self.assertTrue(representatives.isdisjoint(partners))
        self.assertEqual(self_indices | representatives | partners, selected)
        self.assertEqual(operator.m_real, operator.complex_mask_points)
        self.assertEqual(operator.m_real, len(selected))

        height, width = operator.img_shape
        for representative, partner in zip(
            operator.pair_representatives,
            operator.pair_partners,
        ):
            i, j = representative
            self.assertEqual(
                tuple(partner),
                ((-i) % height, (-j) % width),
            )

    def test_forward_batch_matches_rowwise_forward(self):
        operator = make_operator()
        rng = np.random.default_rng(101)
        batch = rng.standard_normal((4, operator.shape[1]))

        expected = np.stack([operator.forward(x) for x in batch])
        actual = operator.forward_batch(batch)

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_adjoint_inner_product_identity(self):
        operator = make_operator()
        rng = np.random.default_rng(202)
        x = rng.standard_normal(operator.shape[1])
        y = rng.standard_normal(operator.shape[0])

        lhs = float(np.dot(operator.forward(x), y))
        rhs = float(np.dot(x, operator.adjoint(y)))

        self.assertLess(relative_inner_product_error(lhs, rhs), 1e-10)

    def test_rows_are_orthonormal(self):
        operator = make_operator()
        rng = np.random.default_rng(303)
        y = rng.standard_normal(operator.shape[0])

        reconstructed = operator.forward(operator.adjoint(y))
        relative_error = np.linalg.norm(reconstructed - y) / max(
            1.0,
            np.linalg.norm(y),
        )

        self.assertLess(relative_error, 1e-10)

    def test_small_explicit_matrix_has_full_row_rank(self):
        operator = make_operator(size=8, rays=3)
        identity = np.eye(operator.shape[1])
        matrix = np.stack(
            [operator.forward(column) for column in identity],
            axis=1,
        )

        self.assertEqual(matrix.shape, operator.shape)
        self.assertEqual(np.linalg.matrix_rank(matrix), operator.m_real)

    def test_arbitrary_noisy_measurement_is_reachable(self):
        operator = make_operator()
        rng = np.random.default_rng(404)
        b = rng.standard_normal(operator.shape[0])

        residual = operator.forward(operator.adjoint(b)) - b
        relative_residual = np.linalg.norm(residual) / max(
            1.0,
            np.linalg.norm(b),
        )

        self.assertLess(relative_residual, 1e-10)

    def test_exact_realized_snr_and_problem_diagnostics(self):
        cfg = SimpleNamespace(
            img_size=16,
            rays=5,
            wavelet="haar",
            phantom_name="shepp_logan",
            noise_sigma=None,
            snr_db=33.0,
            seed=42,
        )
        np.random.seed(cfg.seed)
        problem = build_csmri_problem(cfg)

        measured_snr_db = 20.0 * np.log10(
            np.linalg.norm(problem["b_exact"])
            / np.linalg.norm(problem["noise"])
        )
        self.assertLess(abs(measured_snr_db - cfg.snr_db), 1e-8)
        self.assertLess(abs(problem["realized_snr_db"] - cfg.snr_db), 1e-8)
        self.assertEqual(problem["noise"].shape, (problem["m_real"],))
        self.assertTrue(problem["mask_is_conjugate_symmetric"])
        self.assertLess(problem["adjoint_relative_error"], 1e-10)
        self.assertLess(problem["row_isometry_relative_error"], 1e-10)
        self.assertLess(problem["consistency_relative_residual"], 1e-10)
        self.assertEqual(problem["f_star"], 0.0)

    def test_operator_rejects_mask_without_conjugate_partner(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[0, 1] = True

        with self.assertRaisesRegex(ValueError, "not conjugate symmetric"):
            CSMRIWaveletOperator(
                mask,
                wavelet_name="haar",
                img_shape=(8, 8),
            )


if __name__ == "__main__":
    unittest.main()
