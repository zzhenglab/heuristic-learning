import unittest
from evaluate import ROOT, dataset, loss, predict
import numpy as np
from xyz import read_xyz, energy, forces
from force import EXAMPLE, directions, site
from predict import BASES, predict as peak_area
from analysis.benzene_energy import ring
from analysis.geometry import geometry


class Benzene(unittest.TestCase):
    def setUp(self):
        self.z, self.x = read_xyz(ROOT / "examples" / "benzene.xyz")

    def test_energy(self):
        e = energy(self.z, self.x)
        self.assertAlmostEqual(e[0], -146524.071772, places=6)
        permutation = np.random.default_rng(3).permutation(12)
        changed = energy(self.z[permutation], self.x[:, permutation] + [1, 2, 3])
        np.testing.assert_allclose(e, changed, rtol=0, atol=1e-8)

    def test_force(self):
        delta = np.zeros_like(self.x)
        delta[0, 0, 2] = 1e-5
        slope = (energy(self.z, self.x + delta) - energy(self.z, self.x - delta)) / 2e-5
        force = forces(self.z, self.x)
        self.assertAlmostEqual(force[0, 0, 2], -slope[0], places=5)
        np.testing.assert_allclose(force.sum(1), 0, atol=1e-9)

    def test_force_direction(self):
        h, D = site(EXAMPLE, 8)
        np.testing.assert_allclose(h, [0.000721971], atol=1e-9)
        np.testing.assert_allclose(D, [-0.179994304], atol=1e-9)
        local, corrected = directions(h, D)
        self.assertEqual((int(local[0]), int(corrected[0])), (-1, 1))
        with self.assertRaises(ValueError):
            site(EXAMPLE, 1)

    def test_plane_orientation(self):
        c, h = ring(self.z, self.x)
        left, right = geometry(c, h), geometry(c, h, -1)
        np.testing.assert_array_equal(left["pred"]["third"], -right["pred"]["third"])
        np.testing.assert_array_equal(left["disagree"], right["disagree"])
        np.testing.assert_array_equal(left["pred"]["third"], -np.sign(3 * left["f"] + left["dt"]))


class Coupling(unittest.TestCase):
    def test_predictions(self):
        areas = {base: peak_area(base) for base in BASES}
        np.testing.assert_allclose(areas["CsF"], [79.21866427, 88.72591694], rtol=0, atol=1e-7)
        np.testing.assert_allclose(areas["Et3N"], [85.71439080, 87.61411117], rtol=0, atol=1e-7)
        np.testing.assert_allclose(areas["NaOH"], [81.89197423, 82.21312398], rtol=0, atol=1e-7)
        np.testing.assert_allclose(areas["K3PO4"], [75.44278918, 76.69604524], rtol=0, atol=1e-7)
        best = [max(areas, key=lambda b: areas[b][i]) for i in range(2)]
        self.assertEqual(best, ["Et3N", "CsF"])

    def test_outside_menu(self):
        with self.assertRaises(ValueError):
            peak_area("NaCl")


class Evaluation(unittest.TestCase):
    def test_development(self):
        x, y, q, expected = dataset("barrier", development=True)
        self.assertEqual((len(x), len(q)), (1440, 360))
        computed = predict("barrier", ROOT / "programs/barrier/initial.py", (x, y, q))
        self.assertAlmostEqual(loss("barrier", computed, expected), 10.52615220, places=7)

    def test_precursors(self):
        actual = [[["Si3N4", "AlN", "Al2O3"]]]
        guess = [["AlN", "Si3N4", "Al2O3", "O2"]]
        self.assertEqual(loss("precursors", guess, actual), 0)
        self.assertEqual(loss("precursors", [["AlN", "Si3N4"]], actual), 100)


if __name__ == "__main__":
    unittest.main()
