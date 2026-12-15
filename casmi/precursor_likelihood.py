"""Use neutral precursor accuracy when ordering database structures."""
import numpy as np


def precursor_priority(retrieval_score, measured_mass, candidate_mass, offset_ppm=0., scale_ppm=1.):
    """A tempered Student-t likelihood with three degrees of freedom and a scale in ppm."""
    scores = np.array(retrieval_score, dtype=np.float64, copy=True)
    masses = np.asarray(candidate_mass, dtype=np.float64)
    if scores.shape != masses.shape:
        raise ValueError('Candidate masses and retrieval scores must align')
    if not np.isfinite(measured_mass) or measured_mass <= 0.:
        return scores
    if not np.isfinite(offset_ppm) or not np.isfinite(scale_ppm) or scale_ppm <= 0.:
        raise ValueError('Invalid precursor mass calibration')
    valid = np.isfinite(masses) & (masses > 0.)
    residual = 1.e6 * (measured_mass / masses[valid] - 1.) - offset_ppm
    scores[valid] -= .80 * np.log1p((residual / scale_ppm) ** 2 / 3.)
    return scores
