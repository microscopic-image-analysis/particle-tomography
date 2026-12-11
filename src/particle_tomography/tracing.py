"""Atom tracing on the Gaussians of a reconstruction, without a voxel grid.

The steps are those of the feature finding of Crocker and Grier as implemented in ``trackpy.locate``: band-pass the
density, take its local maxima, discard the weak ones and those too close to a brighter one, and integrate the density
around each maximum. For a mixture of isotropic Gaussians of one width every step has a closed form:

* Smoothing a Gaussian with a Gaussian gives a wider Gaussian. The band-passed density is therefore the mixture with
  a slightly wider kernel (noise smoothing) minus the mixture with a much wider kernel (background).
* Its maxima are found by gradient ascent started at every Gaussian centre.
* The integral of a Gaussian over a ball is known in closed form.

All lengths are in the same unit as the centres and the bandwidth.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import erf

CUTOFF = 3.0            # Gaussians further away than this many standard deviations are neglected
STEPS_PER_SEARCH = 5    # ascent steps between two neighbour searches
MAX_SEARCHES = 200


def trace_atoms(centres, weights, bandwidth, diameter, separation=None, smoothing=1.0, threshold=0.4, device="cpu"):
    """Locate the atoms of a mixture of isotropic Gaussians.

    Parameters
    ----------
    centres : np.ndarray, shape (K, 3)
    weights : np.ndarray, shape (K,)
    bandwidth : float
        Standard deviation of the Gaussians.
    diameter : float
        Size of an atom. Sets the width of the background that is subtracted and the ball in which the density is
        integrated.
    separation : float, optional
        Of two maxima closer than this, only the higher one is kept. Defaults to ``diameter``.
    smoothing : float
        Standard deviation of the smoothing applied before the maxima are searched. It merges the Gaussians that
        together represent one atom.
    threshold : float
        Maxima lower than this fraction of the median maximum are discarded.
    device : str
        Device of the gradient ascent.

    Returns
    -------
    positions : np.ndarray, shape (M, 3)
    intensities : np.ndarray, shape (M,)
        Density integrated over a ball of the given diameter around every position.
    """
    centres = np.asarray(centres, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    bandwidth = float(bandwidth)
    separation = diameter if separation is None else separation
    narrow = np.hypot(bandwidth, smoothing)
    wide = np.hypot(bandwidth, diameter / np.sqrt(12))   # a Gaussian with the variance of a box of side `diameter`
    tree = cKDTree(centres)

    positions = _ascend(centres, weights, tree, narrow, wide, tolerance=1e-2 * bandwidth, device=device)
    height = _sum_over_gaussians(positions, tree, weights, CUTOFF * wide,
                                 lambda distance: _gaussian(distance, narrow) - _gaussian(distance, wide))

    # Several Gaussians climb to the same maximum, and a weak maximum can sit on the flank of a strong one.
    close = cKDTree(positions).query_pairs(separation, output_type="ndarray")
    lower = np.where(height[close[:, 0]] < height[close[:, 1]], close[:, 0], close[:, 1])
    keep = height > 0
    keep[lower] = False
    keep &= height > threshold * np.median(height[keep])
    positions = positions[keep]

    radius = diameter / 2
    intensities = _sum_over_gaussians(positions, tree, weights, radius + CUTOFF * bandwidth,
                                      lambda distance: _fraction_in_ball(distance, radius, bandwidth))
    return positions, intensities


def _ascend(centres, weights, tree, narrow, wide, tolerance, device):
    """Climb from every centre to a maximum of the mixture of width ``narrow`` minus the mixture of width ``wide``."""
    mu = torch.as_tensor(centres, device=device)
    w = torch.as_tensor(weights, device=device)
    positions = mu.clone()
    moving = torch.arange(len(mu), device=device)
    for _ in range(MAX_SEARCHES):
        if len(moving) == 0:
            break
        # The neighbours are searched with a margin and kept for a few steps.
        row, col, _ = _neighbours(positions[moving].cpu().numpy(), tree, (CUTOFF + 1) * wide)
        row, col = torch.as_tensor(row, device=device).long(), torch.as_tensor(col, device=device).long()
        x = positions[moving]
        for _ in range(STEPS_PER_SEARCH):
            delta = mu[col] - x[row]
            squared = (delta ** 2).sum(dim=1)
            pull = w[col] * torch.exp(-0.5 * squared / narrow ** 2) / narrow ** 5
            push = w[col] * torch.exp(-0.5 * squared / wide ** 2) / wide ** 5
            gradient = torch.zeros_like(x).index_add_(0, row, (pull - push)[:, None] * delta)
            # An upper bound of the curvature as step size, so that a step cannot overshoot the maximum.
            curvature = torch.zeros_like(x[:, 0]).index_add_(0, row, pull + push * squared / wide ** 2)
            step = gradient / curvature[:, None]
            x = x + step
        positions[moving] = x
        moving = moving[step.norm(dim=1) > tolerance]
    return positions.cpu().numpy()


def _neighbours(positions, tree, radius):
    """All pairs of a position and a Gaussian centre that are closer than ``radius``, and their distances."""
    pairs = cKDTree(positions).sparse_distance_matrix(tree, radius, output_type="coo_matrix")
    return pairs.row, pairs.col, pairs.data


def _sum_over_gaussians(positions, tree, weights, radius, kernel):
    """Weighted sum of ``kernel(distance)`` over the Gaussians within ``radius`` of every position."""
    row, col, distance = _neighbours(positions, tree, radius)
    return np.bincount(row, weights[col] * kernel(distance), minlength=len(positions))


def _gaussian(distance, sigma):
    return np.exp(-0.5 * (distance / sigma) ** 2) / (2 * np.pi * sigma ** 2) ** 1.5


def _fraction_in_ball(distance, radius, sigma):
    """Fraction of an isotropic 3D Gaussian inside a ball whose centre is ``distance`` away from that of the Gaussian."""
    distance = np.maximum(distance, 1e-6 * sigma)   # the expression below has a removable singularity at zero
    inner, outer = (radius - distance) / sigma, (radius + distance) / sigma
    return (0.5 * (erf(inner / np.sqrt(2)) + erf(outer / np.sqrt(2)))
            - sigma / (distance * np.sqrt(2 * np.pi)) * (np.exp(-0.5 * inner ** 2) - np.exp(-0.5 * outer ** 2)))
