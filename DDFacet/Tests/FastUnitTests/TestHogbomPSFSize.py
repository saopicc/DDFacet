import unittest

import numpy as np

from DDFacet.Imager.HOGBOM.ClassImageDeconvMachineHogbom import ClassImageDeconvMachine

NPIX = 65


def give_psf(npix):
    """PSF of a wide-band snapshot with 4 antennas: high sidelobes everywhere"""
    ant = np.array([[0., 0.], [11., 3.], [-4., 9.], [7., -13.]]) / 70.
    x = np.arange(npix) - npix // 2
    psf = np.zeros((npix, npix), np.float32)
    for i in range(4):
        for j in range(i):
            u, v = ant[i] - ant[j]
            for freq in np.linspace(0.6, 1.1, 10):
                psf += np.cos(2 * np.pi * freq * (u * x[:, None] + v * x[None, :])) / 60
    return psf


class FakePSFServer(object):
    def __init__(self, psf):
        self.CubeMeanVariablePSF = psf[None, None, None]
        self.NPSF = psf.shape
        self.ImageShape = (1, 1, NPIX, NPIX)

    def setLocation(self, x, y):
        pass

    def GivePSF(self):
        return self.CubeMeanVariablePSF[0], self.CubeMeanVariablePSF[0]


class FakeFreqMachine(object):
    def Fit(self, Iapp, JonesNorm, W):
        return Iapp.copy()

    def Eval(self, Coeffs):
        return Coeffs


class FakeModelMachine(object):
    FreqMachine = FakeFreqMachine()

    def __init__(self, gain):
        self.gain = gain
        self.model = np.zeros((NPIX, NPIX), np.float64)

    def AppendComponentToDictStacked(self, key, Sols, pol_array_index):
        self.model[key] += self.gain * Sols[0]


class TestHogbomPSFSize(unittest.TestCase):
    """Hogbom with a facet PSF that is smaller than the image, see issue #77"""

    def clean(self, npsf, nmajor, divergence_factor=1.3, use_edge_level=True):
        """Cleans a 1 Jy source at the centre of the image. Returns machine and the peak residual after each major cycle"""
        GD = {"Freq": {"NBand": 1},
              "Hogbom": {"LinearPeakfinding": "joint", "MinorDivergenceFactor": divergence_factor},
              "Deconv": {"AllowNegative": 1, "NumRMSSamples": 0, "Gain": 0.1}}
        full = give_psf(2 * NPIX - 1)
        c, h = NPIX - 1, npsf // 2
        model = FakeModelMachine(GD["Deconv"]["Gain"])
        machine = ClassImageDeconvMachine(GD=GD, ModelMachine=model, NCPU=1, MaxMinorIter=5000, PeakFactor=0.05,
                                          CycleFactor=0, RMSFactor=0, FluxThreshold=0)
        machine.PSFServer = FakePSFServer(full[c - h:c + h + 1, c - h:c + h + 1].copy())
        machine.PSFEdgeLevel = machine.GivePSFEdgeLevel() if use_edge_level else 0
        machine.setSideLobeLevel(0., 0)
        sky = np.zeros((NPIX, NPIX))
        sky[NPIX // 2, NPIX // 2] = 1
        peaks = []
        for _ in range(nmajor + 1):
            residual = np.zeros((1, 1, NPIX, NPIX), np.float32)
            for x, y in np.argwhere(sky - model.model):
                residual[0, 0] += (sky - model.model)[x, y] * full[c - x:c - x + NPIX, c - y:c - y + NPIX]
            peaks.append(np.abs(residual).max())
            if len(peaks) <= nmajor:
                machine.SetDirty({"ImageCube": residual.copy(), "MeanImage": residual.copy(),
                                  "WeightChansImages": np.ones((1, 1)),
                                  "JonesNorm": np.ones((1, 1, NPIX, NPIX), np.float32)})
                machine.Deconvolve()
        return machine, peaks

    def test_small_psf_converges(self):
        machine, peaks = self.clean(39, 10)
        self.assertGreater(machine.PSFEdgeLevel, 0.05)
        self.assertLess(peaks[-1], 0.02)

    def test_full_psf_has_no_extra_threshold(self):
        machine, peaks = self.clean(2 * NPIX - 1, 1)
        self.assertEqual(machine.PSFEdgeLevel, 0)
        self.assertLess(peaks[1], 0.05)

    def test_divergence_is_stopped(self):
        machine, _ = self.clean(39, 1, use_edge_level=False)
        self.assertLess(machine._niter[0], 5000)
        self.assertLess(np.abs(machine._MeanDirty).max(), 1)


if __name__ == "__main__":
    unittest.main()
