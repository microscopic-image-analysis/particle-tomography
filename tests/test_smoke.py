from pathlib import Path

import numpy as np
import torch

from particle_tomography import ParticleTomographyModel, reconstruct
from particle_tomography.config import InputDataConfig
from particle_tomography.data import load_protein_data, load_protein_ground_truth
from particle_tomography.utils import fsc


ROOT = Path(__file__).resolve().parents[1]
PROTEIN_DIR = ROOT / "data" / "protein"


def tiny_inputs():
    images = np.ones((2, 4, 4), dtype=np.float32)
    rotations = np.repeat(np.eye(3, dtype=np.float32)[None], images.shape[0], axis=0)
    shifts = np.zeros((images.shape[0], 2), dtype=np.float32)
    return images, rotations, shifts


def test_bundled_protein_loader_shapes():
    paths = InputDataConfig(
        projection_file=PROTEIN_DIR / "projections_6b3r_wedge40_step-2.0_pixel-132_blur-0.6299118258855213.npz",
        rotations_file=PROTEIN_DIR / "projections_6b3r_wedge40_step-2.0_euler_angles.txt",
    )

    images, rotations, angles = load_protein_data(paths, return_angles=True)
    true_volume = load_protein_ground_truth(PROTEIN_DIR / "6b3r_pixel-132_blur-0.6299118258855213.npz")

    assert images.shape == (71, 132, 132)
    assert rotations.shape == (71, 3, 3)
    assert angles.shape == (71, 3)
    assert true_volume.shape == (132, 132, 132)
    assert images.dtype == np.float32
    assert true_volume.dtype == np.float32


def test_model_initialization_is_cpu_only_and_seed_isolated():
    images, rotations, shifts = tiny_inputs()
    images = torch.from_numpy(images)
    rotations = torch.from_numpy(rotations)
    shifts = torch.from_numpy(shifts)

    torch.manual_seed(123)
    expected = torch.rand(4)
    torch.manual_seed(123)

    model = ParticleTomographyModel(
        images,
        rotations,
        shifts,
        num_points=5,
        device="cpu",
        random_seed=0,
    )

    assert torch.equal(torch.rand(4), expected)
    assert model.points.shape == (5, 3)
    assert model.get_shifts().shape == (2, 2)
    assert model.points.device.type == "cpu"


def test_tiny_reconstruction_runs_on_cpu_and_reports_r_factor():
    images, rotations, shifts = tiny_inputs()

    model = reconstruct(
        images,
        rotations,
        shifts=shifts,
        num_points=6,
        total_iterations=0,
        num_rejuvenates=0,
        batch_size=2,
        device="cpu",
        random_seed=0,
    )

    assert model.points.shape == (6, 3)
    assert np.isfinite(model.get_r_factor())


def test_model_save_and_load_roundtrip(tmp_path):
    images, rotations, shifts = tiny_inputs()
    model = reconstruct(
        images,
        rotations,
        shifts=shifts,
        num_points=6,
        total_iterations=0,
        num_rejuvenates=0,
        batch_size=2,
        device="cpu",
        random_seed=0,
    )

    path = tmp_path / "model.pt"
    model.save_model(path)
    loaded = ParticleTomographyModel.from_saved_state(path, device="cpu")

    assert loaded.num_points == model.num_points
    assert loaded.points.shape == model.points.shape
    assert loaded.get_shifts().shape == (1, 2)
    assert torch.allclose(loaded.points.detach().cpu(), model.points.detach().cpu())


def test_fsc_identical_volume_is_one():
    rng = np.random.default_rng(0)
    volume = rng.normal(size=(4, 4, 4)).astype(np.float32)
    frequencies, correlations = fsc(volume, volume, n_bins=2)

    assert frequencies.shape == correlations.shape
    assert np.allclose(correlations, 1.0)


def test_fraction_of_gaussian_in_ball():
    from particle_tomography.tracing import _fraction_in_ball

    # Centred ball of two standard deviations: erf(sqrt(2)) - sqrt(2 / pi) * 2 * exp(-2)
    assert np.isclose(_fraction_in_ball(np.array([0.0]), 2.0, 1.0)[0], 0.7385358700508894)
    # Off-centre ball, against Monte Carlo integration
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(400_000, 3))
    expected = np.mean(np.linalg.norm(samples - np.array([1.5, 0.0, 0.0]), axis=1) < 2.0)
    assert np.isclose(_fraction_in_ball(np.array([1.5]), 2.0, 1.0)[0], expected, atol=3e-3)


def test_trace_atoms_finds_atoms_made_of_several_gaussians():
    rng = np.random.default_rng(0)
    atoms = np.array([[-8.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 9.0, 0.0]])   # pixels from the centre
    gaussians_per_atom = (2, 4, 8)
    points = np.concatenate([atom + 0.2 * rng.normal(size=(n, 3)) for atom, n in zip(atoms, gaussians_per_atom)])
    images, rotations, shifts = (torch.ones((2, 32, 32)), torch.eye(3).repeat(2, 1, 1), torch.zeros((2, 2)))
    model = ParticleTomographyModel(images, rotations, shifts, initial_points=torch.from_numpy(points / 16),
                                    start_bandwidth=1.5, device="cpu", random_seed=0)

    positions, intensities = model.trace_atoms(diameter=7)

    order = np.argsort(intensities.numpy())
    assert positions.shape == (3, 3)
    assert np.allclose(positions.numpy()[order] * 16, atoms, atol=0.3)
    assert np.allclose(intensities.numpy()[order] / intensities.min().item(), [1, 2, 4], rtol=0.05)
