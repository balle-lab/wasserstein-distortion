# Copyright 2025 Wasserstein Distortion authors.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied. See the License for the specific language governing
# permissions and limitations under the License.
# ========================================================================================
"""Tests of Wasserstein Distortion metric (PyTorch)."""

# pylint: disable=wrong-import-position
from typing import override
import pytest
torch = pytest.importorskip("torch")
from torch import nn
from wasserstein_distortion.torch import helpers
from wasserstein_distortion.torch import pretrained_features
from wasserstein_distortion.torch import wasserstein


def test_lowpass_behavior():
    """Verifies that lowpass() correctly performs spatial downsampling.

    Checks
    ------
    - The spatial resolution is halved when downsampling.
    - The value range stays between 0 and 1, the same as the input.
    """
    noise = torch.rand(1, 1, 64, 64, generator=torch.Generator().manual_seed(0))
    filtered = helpers.lowpass(noise, downsample=(0, 0))
    assert filtered.shape == (1, 1, 32, 32)
    assert torch.all(filtered >= 0) and torch.all(filtered <= 1)


def test_lowpass_preserves_leading_dims_and_dtype():
    """Verifies that lowpass() filters each 2D slice separately.

    Checks
    ------
    - Arbitrary leading dimensions are preserved.
    - Each slice is filtered independently of the others.
    - The dtype is preserved.
    """
    x = torch.randn(2, 3, 4, 16, 16, dtype=torch.float64)
    filtered = helpers.lowpass(x)
    assert filtered.shape == x.shape
    assert filtered.dtype == torch.float64
    torch.testing.assert_close(filtered[1, 2], helpers.lowpass(x[1, 2]))


def test_lowpass_preserves_constant_in_interior():
    """Verifies that the lowpass filter weights sum to one."""
    x = torch.full((1, 1, 16, 16), 3.0)
    filtered = helpers.lowpass(x)
    torch.testing.assert_close(filtered[..., 1:-1, 1:-1], x[..., 1:-1, 1:-1])


@pytest.mark.parametrize("offset", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("size", [(16, 16), (15, 17), (1, 4), (3, 1), (1, 1)])
def test_lowpass_offset_equals_subsampled_lowpass(offset, size):
    """Verifies that lowpass() subsamples correctly when downsampling.

    Checks
    ------
    - The result equals the result without downsampling, subsampled with the same
      offset.
    - Dimensions of length one don't become empty.
    """
    x = torch.randn(2, *size, generator=torch.Generator().manual_seed(0))
    filtered = helpers.lowpass(x, downsample=offset)
    expected = helpers.subsample(helpers.lowpass(x), offset)
    torch.testing.assert_close(filtered, expected)
    assert filtered.numel() > 0


def test_lowpass_offset_raises_for_invalid_arguments():
    """Verifies that lowpass() and subsample() reject invalid offsets."""
    x = torch.zeros(1, 8, 8)
    with pytest.raises(ValueError):
        helpers.lowpass(x, downsample=(2, 0))
    with pytest.raises(ValueError):
        helpers.subsample(x, offset=(0, -1))


def test_lowpass_kernel_cached_in_inference_mode_supports_autograd():
    """Verifies that a kernel first cached in inference mode still works with autograd."""
    helpers._lowpass_kernel.cache_clear()  # pylint: disable=protected-access  # pyright: ignore[reportPrivateUsage]
    with torch.inference_mode():
        helpers.lowpass(torch.ones(1, 8, 8))
    x = torch.ones(1, 8, 8, requires_grad=True)
    helpers.lowpass(x).sum().backward()
    assert x.grad is not None


def test_lower_limit_forward_and_gradient():
    """Verifies the forward pass and the faked gradients of lower_limit().

    Checks
    ------
    - The forward pass clamps from below.
    - Gradients pass through where the limit is inactive.
    - Where the limit is active, only negative gradients pass through.
    """
    x = torch.tensor([-1.0, -1.0, 1.0, 1.0], requires_grad=True)
    y = helpers.lower_limit(x, 0.0)
    torch.testing.assert_close(y, torch.tensor([0.0, 0.0, 1.0, 1.0]))
    y.backward(torch.tensor([1.0, -1.0, 1.0, -1.0]))
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.tensor([0.0, -1.0, 1.0, -1.0]))


def test_safe_sqrt_forward_and_gradient():
    """Verifies the forward pass and the capped gradient of safe_sqrt().

    Checks
    ------
    - The forward pass equals the square root.
    - The gradient equals that of the square root where it is below the limit.
    - The gradient is capped at the limit, including at zero.
    """
    x = torch.tensor([0.0, 1e-8, 4.0], requires_grad=True)
    y = helpers.safe_sqrt(x, 100.0)
    torch.testing.assert_close(y, torch.sqrt(x.detach()))
    y.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, torch.tensor([100.0, 100.0, 0.25]))


def test_compute_multiscale_stats_behavior():
    """Verifies that compute_multiscale_stats() behaves correctly on constant input.

    Checks
    ------
    - Variance is near-zero at all pyramid levels (away from the borders).
    - The mean equals the constant (away from the borders).
    - The pyramid resolution halves at each level as expected.
    """
    constant_value = 5.0
    x = torch.full((1, 1, 64, 64), constant_value)

    means, variances = wasserstein.compute_multiscale_stats(x, num_levels=3)

    assert len(means) == len(variances) == 3
    for level, (m, v) in enumerate(zip(means, variances)):
        size = 64 // 2**level
        assert m.shape == v.shape == (1, 1, size, size)
        # Zero padding affects one more border pixel at each level.
        margin = level + 1
        interior = (..., slice(margin, -margin), slice(margin, -margin))
        torch.testing.assert_close(
            v[interior], torch.zeros_like(v[interior]), atol=1e-5, rtol=0
        )
        torch.testing.assert_close(
            m[interior], torch.full_like(m[interior], constant_value)
        )


def test_compute_multiscale_stats_non_constant():
    """Verifies variance computation on non-uniform input (checkerboard pattern).

    Checks
    ------
    - Variance is non-negative (up to numerics) and positive somewhere at each level.
    - The spatial resolution halves at each level.
    """
    x = torch.zeros(1, 1, 64, 64)
    x[..., 0::2, 0::2] = 1.0
    x[..., 1::2, 1::2] = 1.0

    means, variances = wasserstein.compute_multiscale_stats(x, num_levels=3)

    for level in range(3):
        assert torch.all(variances[level] >= -1e-5)
        assert torch.any(variances[level] > 1e-2)
        size = 64 // 2**level
        assert means[level].shape == (1, 1, size, size)


def test_wasserstein_distortion_behavior():
    """Verifies the correct behavior of wasserstein_distortion().

    Checks
    ------
    - The distance is zero when comparing identical features.
    - The distance is positive when comparing different features.
    - The function raises an error if the feature shapes don't match.
    - The function raises an error if the sigma map shape doesn't match.
    """
    features_a = torch.ones(1, 1, 32, 32)
    log2_sigma = torch.zeros(1, 1, 32, 32)

    result = wasserstein.wasserstein_distortion(features_a, features_a, log2_sigma)
    assert result.shape == (1,)
    assert result == 0.0

    result = wasserstein.wasserstein_distortion(features_a, 2 * features_a, log2_sigma)
    assert result > 0.0

    with pytest.raises(ValueError):
        wasserstein.wasserstein_distortion(
            features_a, torch.ones(1, 1, 16, 16), log2_sigma
        )
    with pytest.raises(ValueError):
        wasserstein.wasserstein_distortion(
            features_a, features_a, torch.zeros(1, 1, 16, 16)
        )


def test_wasserstein_distortion_sigma_zero_is_rms():
    """Verifies that with zero sigma, the distortion reduces to an RMS distance."""
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    features_b = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    log2_sigma = torch.zeros(2, 1, 16, 16, dtype=torch.float64)

    result = wasserstein.wasserstein_distortion(features_a, features_b, log2_sigma)
    squared_error = torch.square(features_a - features_b)
    expected = torch.sqrt(torch.sum(torch.mean(squared_error, dim=(2, 3)), dim=1))
    torch.testing.assert_close(result, expected)


NORMS = [(2.0, 2.0), (1.0, 1.0), (1.0, 2.0), (2.0, 1.0), (3.0, 1.5)]


@pytest.mark.parametrize("norm_spatial, norm_channels", NORMS)
def test_wasserstein_distortion_sigma_zero_composite_norm(norm_spatial, norm_channels):
    """Verifies the composite norm against a direct computation with zero sigma."""
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    features_b = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    weight = torch.tensor([1.0, 3.0, 0.5, 2.0], dtype=torch.float64)

    result = wasserstein.wasserstein_distortion(
        features_a,
        features_b,
        torch.zeros(2, 1, 16, 16, dtype=torch.float64),
        weight=weight,
        norm_spatial=norm_spatial,
        norm_channels=norm_channels,
    )
    diff = torch.abs(features_a - features_b)
    spatial = torch.mean(diff**norm_spatial, dim=(2, 3)) ** (1 / norm_spatial)
    expected = torch.sum(weight * spatial**norm_channels, dim=1) ** (1 / norm_channels)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("norm_spatial, norm_channels", NORMS)
def test_wasserstein_distortion_skip_final_root(norm_spatial, norm_channels):
    """Verifies that skip_final_root returns the q-th power of the distortion.

    Checks
    ------
    - The scalar with skip_final_root is the q-th power of the scalar without it.
    - The mean of the map with skip_final_root is the un-rooted scalar.
    - The un-rooted map is the rooted map scaled by the (q - 1)-th power of the scalar.
    """
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    features_b = torch.randn(2, 4, 16, 16, generator=generator, dtype=torch.float64)
    log2_sigma = 4 * torch.rand(2, 1, 16, 16, generator=generator, dtype=torch.float64)
    kwargs = dict(
        weight=torch.tensor([1.0, 3.0, 0.5, 2.0], dtype=torch.float64),
        norm_spatial=norm_spatial,
        norm_channels=norm_channels,
    )

    dist = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, **kwargs
    )
    unrooted = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, skip_final_root=True, **kwargs
    )
    torch.testing.assert_close(unrooted, dist**norm_channels)

    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, return_wd_map=(16, 16), **kwargs
    )
    unrooted_map = wasserstein.wasserstein_distortion(
        features_a,
        features_b,
        log2_sigma,
        return_wd_map=(16, 16),
        skip_final_root=True,
        **kwargs,
    )
    torch.testing.assert_close(
        unrooted_map.mean(dim=(1, 2)), unrooted, rtol=1e-3, atol=0.0
    )
    torch.testing.assert_close(
        unrooted_map,
        dist[:, None, None] ** (norm_channels - 1) * wd_map,
        rtol=1e-3,
        atol=1e-6,
    )


@pytest.mark.parametrize("norm_spatial, norm_channels", NORMS)
def test_wasserstein_distortion_composite_norm_map_and_gradients(
    norm_spatial, norm_channels
):
    """Verifies distortion maps and gradients for composite norms.

    Checks
    ------
    - The spatial means of the distortion maps approximately equal the distortions.
    - The maps are zero for identical features.
    - Gradients are finite, also for identical and constant features.
    """
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(2, 4, 32, 32, generator=generator, dtype=torch.float64)
    features_b = torch.randn(2, 4, 32, 32, generator=generator, dtype=torch.float64)
    log2_sigma = 5 * torch.rand(2, 1, 32, 32, generator=generator, dtype=torch.float64)
    kwargs = dict(
        weight=torch.tensor([1.0, 3.0, 0.5, 2.0], dtype=torch.float64),
        norm_spatial=norm_spatial,
        norm_channels=norm_channels,
    )

    dist = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, **kwargs
    )
    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, return_wd_map=(32, 32), **kwargs
    )
    torch.testing.assert_close(wd_map.mean(dim=(1, 2)), dist, rtol=1e-3, atol=0.0)
    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_a, log2_sigma, return_wd_map=(32, 32), **kwargs
    )
    torch.testing.assert_close(wd_map, torch.zeros_like(wd_map))

    for fa, fb in [(features_a, features_b), (features_a, features_a), (None, None)]:
        if fa is None:
            fa = torch.ones(1, 2, 16, 16, dtype=torch.float64)
            fb, ls = fa, torch.full((1, 1, 16, 16), 3.0, dtype=torch.float64)
            kw = dict(norm_spatial=norm_spatial, norm_channels=norm_channels)
        else:
            ls, kw = log2_sigma, kwargs
        for return_wd_map in [None, (16, 16)]:
            fb = fb.detach().clone().requires_grad_(True)
            wasserstein.wasserstein_distortion(
                fa, fb, ls, return_wd_map=return_wd_map, **kw
            ).sum().backward()
            assert fb.grad is not None
            assert torch.all(torch.isfinite(fb.grad))


@pytest.mark.parametrize("norm", [0.0, -1.0, float("inf"), float("nan")])
def test_wasserstein_distortion_invalid_norm_raises(norm):
    """Verifies that invalid norm exponents are rejected."""
    features = torch.ones(1, 2, 16, 16)
    log2_sigma = torch.zeros(1, 1, 16, 16)
    with pytest.raises(ValueError):
        wasserstein.wasserstein_distortion(
            features, features, log2_sigma, norm_spatial=norm
        )
    with pytest.raises(ValueError):
        wasserstein.wasserstein_distortion(
            features, features, log2_sigma, norm_channels=norm
        )
    with pytest.raises(ValueError):
        wasserstein.WassersteinDistortion(lambda x: [x], norm_spatial=norm)


def test_wasserstein_distortion_is_symmetric():
    """Verifies that swapping the two feature tensors doesn't change the distortion."""
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(1, 4, 16, 16, generator=generator)
    features_b = torch.randn(1, 4, 16, 16, generator=generator)
    log2_sigma = 4 * torch.rand(1, 1, 16, 16, generator=generator)

    result_ab = wasserstein.wasserstein_distortion(features_a, features_b, log2_sigma)
    result_ba = wasserstein.wasserstein_distortion(features_b, features_a, log2_sigma)  # pylint: disable=arguments-out-of-order
    torch.testing.assert_close(result_ab, result_ba)


def test_wasserstein_distortion_batch_is_per_example():
    """Verifies that a batched call returns the results of per-example calls."""
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(3, 4, 16, 16, generator=generator, dtype=torch.float64)
    features_b = torch.randn(3, 4, 16, 16, generator=generator, dtype=torch.float64)
    log2_sigma = 4 * torch.rand(3, 1, 16, 16, generator=generator, dtype=torch.float64)

    batched = wasserstein.wasserstein_distortion(features_a, features_b, log2_sigma)
    individual = [
        wasserstein.wasserstein_distortion(
            features_a[i : i + 1], features_b[i : i + 1], log2_sigma[i : i + 1]
        )
        for i in range(3)
    ]
    assert batched.shape == (3,)
    torch.testing.assert_close(batched, torch.cat(individual))


def test_wasserstein_distortion_gradients_are_finite():
    """Verifies that gradients are finite even where feature variances are zero."""
    features_a = torch.ones(1, 2, 16, 16)
    features_b = torch.ones(1, 2, 16, 16, requires_grad=True)
    log2_sigma = torch.full((1, 1, 16, 16), 3.0)

    dist = wasserstein.wasserstein_distortion(features_a, features_b, log2_sigma)
    dist.sum().backward()
    assert features_b.grad is not None
    assert torch.all(torch.isfinite(features_b.grad))


@pytest.mark.parametrize("shape", [(64, 64), (33, 32), (32, 33)])
def test_multi_wasserstein_distortion_rejects_features_larger_than_sigma(shape):
    """Verifies that feature tensors larger than the sigma map are rejected."""
    features = [torch.ones(1, 1, *shape)]
    with pytest.raises(ValueError, match="larger"):
        wasserstein.multi_wasserstein_distortion(
            features, features, torch.zeros(1, 1, 32, 32)
        )


def test_multi_wasserstein_distortion_behavior():
    """Verifies the correct behavior of multi_wasserstein_distortion().

    Checks
    ------
    - The distance is zero when features are identical.
    - The distance is positive when features differ.
    - The function raises an error if:
        - The list lengths differ.
        - Any feature shape in the lists doesn't match.
    """
    features_a = [torch.ones(1, 1, 32, 32), torch.ones(1, 1, 16, 16)]
    log2_sigma = torch.zeros(1, 1, 64, 64)

    result = wasserstein.multi_wasserstein_distortion(features_a, features_a, log2_sigma)
    assert result == 0.0

    features_b = [2 * f for f in features_a]
    result = wasserstein.multi_wasserstein_distortion(features_a, features_b, log2_sigma)
    assert result > 0.0

    with pytest.raises(ValueError):
        wasserstein.multi_wasserstein_distortion(
            features_a, features_a[:1], log2_sigma
        )
    with pytest.raises(ValueError):
        wasserstein.multi_wasserstein_distortion(
            features_a, [torch.ones(1, 1, 32, 32), torch.ones(1, 1, 8, 8)], log2_sigma
        )


def test_multi_wasserstein_distortion_weights():
    """Verifies the weighting of feature tensors in multi_wasserstein_distortion().

    Checks
    ------
    - The result equals the weighted composite norm of the per-tensor distortions.
    - Unit weights give the same result as no weights.
    - The function raises an error if the number of weights is wrong.
    """
    generator = torch.Generator().manual_seed(0)
    shapes = [(1, 2, 32, 32), (1, 2, 16, 16)]
    features_a = [torch.rand(s, generator=generator) for s in shapes]
    features_b = [torch.rand(s, generator=generator) for s in shapes]
    log2_sigma = 2 * torch.rand(1, 1, 32, 32, generator=generator)

    parts = [
        wasserstein.multi_wasserstein_distortion([fa], [fb], log2_sigma)
        for fa, fb in zip(features_a, features_b)
    ]
    result = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=[0.5, 3.0]
    )
    expected = torch.sqrt(0.5 * parts[0] ** 2 + 3.0 * parts[1] ** 2)
    torch.testing.assert_close(result, expected)

    unweighted = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma
    )
    result = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=[1.0, 1.0]
    )
    torch.testing.assert_close(result, unweighted)

    with pytest.raises(ValueError):
        wasserstein.multi_wasserstein_distortion(
            features_a, features_b, log2_sigma, weights=[1.0]
        )


def test_wasserstein_distortion_channel_weight():
    """Verifies per-channel weighting in wasserstein_distortion().

    Checks
    ------
    - A vector weight gives the composite norm of the per-channel distortions.
    - A scalar weight scales the distortion by its q-th root.
    - The function raises an error if the weight has the wrong shape.
    """
    generator = torch.Generator().manual_seed(0)
    features_a = torch.rand(2, 3, 32, 32, generator=generator)
    features_b = torch.rand(2, 3, 32, 32, generator=generator)
    log2_sigma = 2 * torch.rand(2, 1, 32, 32, generator=generator)

    channels = torch.stack(
        [
            wasserstein.wasserstein_distortion(
                features_a[:, c : c + 1], features_b[:, c : c + 1], log2_sigma
            )
            for c in range(3)
        ]
    )
    weight = torch.tensor([0.5, 2.0, 4.0])
    result = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, weight=weight
    )
    torch.testing.assert_close(
        result, torch.sqrt(torch.sum(weight[:, None] * channels**2, dim=0))
    )

    unweighted = wasserstein.wasserstein_distortion(features_a, features_b, log2_sigma)
    torch.testing.assert_close(unweighted, torch.sqrt(torch.sum(channels**2, dim=0)))
    result = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, weight=3.0
    )
    torch.testing.assert_close(result, torch.sqrt(torch.tensor(3.0)) * unweighted)

    for bad_weight in (torch.ones(2), torch.ones(3, 1)):
        with pytest.raises(ValueError):
            wasserstein.wasserstein_distortion(
                features_a, features_b, log2_sigma, weight=bad_weight
            )


def test_multi_wasserstein_distortion_mixed_weights():
    """Verifies that multi_wasserstein_distortion() accepts mixed scalar/vector weights."""
    generator = torch.Generator().manual_seed(0)
    shapes = [(1, 3, 32, 32), (1, 2, 16, 16)]
    features_a = [torch.rand(s, generator=generator) for s in shapes]
    features_b = [torch.rand(s, generator=generator) for s in shapes]
    log2_sigma = 2 * torch.rand(1, 1, 32, 32, generator=generator)

    vector = torch.tensor([0.5, 2.0, 4.0])
    part_0 = wasserstein.multi_wasserstein_distortion(
        features_a[:1], features_b[:1], log2_sigma, weights=[vector]
    )
    part_1 = wasserstein.multi_wasserstein_distortion(
        features_a[1:], features_b[1:], log2_sigma
    )
    result = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=[vector, 3.0]
    )
    expected = torch.sqrt(part_0**2 + 3.0 * part_1**2)
    torch.testing.assert_close(result, expected)

    with pytest.raises(ValueError):
        wasserstein.multi_wasserstein_distortion(
            features_a, features_b, log2_sigma, weights=[1.0, vector]
        )


def test_multi_wasserstein_distortion_skip_final_root():
    """Verifies that multi_wasserstein_distortion() can skip the final root."""
    generator = torch.Generator().manual_seed(0)
    shapes = [(1, 3, 32, 32), (1, 2, 16, 16)]
    features_a = [torch.rand(s, generator=generator) for s in shapes]
    features_b = [torch.rand(s, generator=generator) for s in shapes]
    log2_sigma = 2 * torch.rand(1, 1, 32, 32, generator=generator)
    weights = [0.5, 3.0]

    dist = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=weights
    )
    unrooted = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=weights, skip_final_root=True
    )
    torch.testing.assert_close(unrooted, dist**2)

    wd_map = wasserstein.multi_wasserstein_distortion(
        features_a,
        features_b,
        log2_sigma,
        weights=weights,
        return_wd_map=(32, 32),
    )
    unrooted_map = wasserstein.multi_wasserstein_distortion(
        features_a,
        features_b,
        log2_sigma,
        weights=weights,
        return_wd_map=(32, 32),
        skip_final_root=True,
    )
    torch.testing.assert_close(
        unrooted_map.mean(dim=(1, 2)), unrooted, rtol=1e-3, atol=0.0
    )
    torch.testing.assert_close(
        unrooted_map, dist[:, None, None] * wd_map, rtol=1e-3, atol=1e-6
    )


def test_multi_wasserstein_sigma_scaling(monkeypatch):
    """Validates sigma map scaling for feature tensors with different resolutions.

    Checks
    ------
    - If a feature tensor is smaller (e.g., 32x32 vs. original 64x64 sigma map),
      log2_sigma is adjusted by subtracting log2(size_ratio).
    """
    log2_sigma = torch.full((1, 1, 64, 64), 4.0)
    features = [torch.ones(1, 1, 32, 32)]
    # Expected adjusted sigma: 4 - log2(64/32) = 3
    expected_ls = torch.full((1, 1, 32, 32), 3.0)
    calls = []

    def check_sigma(fa, fb, ls, **kwargs):
        del fa, fb, kwargs
        calls.append(ls)
        return torch.zeros(())

    monkeypatch.setattr(wasserstein, "wasserstein_distortion", check_sigma)
    wasserstein.multi_wasserstein_distortion(features, features, log2_sigma)

    assert len(calls) == 1
    torch.testing.assert_close(calls[0], expected_ls, atol=0.1, rtol=0)


class _PixelsAndPooled(nn.Module):
    """Simple feature extractor for testing."""

    @override
    def forward(self, image):
        return [image, nn.functional.avg_pool2d(image, 2)]  # pylint: disable=not-callable


def test_wasserstein_distortion_module_with_custom_features():
    """Verifies the WassersteinDistortion module with a custom feature extractor.

    Checks
    ------
    - The result equals multi_wasserstein_distortion() on the extracted features.
    - The feature extractor is registered as a submodule.
    - The module raises an error if the image shapes don't match.
    """
    generator = torch.Generator().manual_seed(0)
    image_a = torch.rand(2, 3, 32, 32, generator=generator)
    image_b = torch.rand(2, 3, 32, 32, generator=generator)
    log2_sigma = 3 * torch.rand(2, 1, 32, 32, generator=generator)
    features = _PixelsAndPooled()

    module = wasserstein.WassersteinDistortion(features, num_levels=4)
    result = module(image_a, image_b, log2_sigma)
    expected = wasserstein.multi_wasserstein_distortion(
        features(image_a), features(image_b), log2_sigma, num_levels=4
    )
    torch.testing.assert_close(result, expected)

    assert dict(module.named_children())["features"] is features

    with pytest.raises(ValueError):
        module(image_a, image_b[..., :16], log2_sigma)


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (128, 128)])
def test_wasserstein_distortion_module_rejects_sigma_shape_mismatch(shape):
    """Verifies that the sigma map must have the same height and width as the images."""
    module = wasserstein.WassersteinDistortion(lambda x: [x])
    image = torch.zeros(1, 3, 64, 64)
    with pytest.raises(ValueError, match="same height and width"):
        module(image, image, torch.zeros(1, 1, *shape))


def test_wasserstein_distortion_module_accepts_plain_function():
    """Verifies that the feature extractor can be a plain function."""
    image = torch.rand(1, 3, 16, 16)
    module = wasserstein.WassersteinDistortion(lambda x: [x])
    result = module(image, image, torch.zeros(1, 1, 16, 16))
    assert result == 0.0


@pytest.mark.parametrize("num_layers", [1, 3, 5])
@pytest.mark.parametrize("num_scales", [1, 2])
def test_vgg16_features_shapes(num_layers, num_scales):
    """Verifies the number and shapes of the VGG-16 features (random weights).

    Checks
    ------
    - The image itself is returned first, followed by `num_layers` features per scale.
    - Channels and spatial sizes match the VGG-16 architecture.
    """
    features = pretrained_features.VGG16Features(
        num_scales=num_scales, num_layers=num_layers, pretrained=False
    )
    image = torch.rand(2, 3, 64, 64)
    outputs = features(image)

    assert len(outputs) == 1 + num_layers * num_scales
    assert outputs[0] is image
    channels = [64, 128, 256, 512, 512]
    for scale in range(num_scales):
        for layer in range(num_layers):
            size = 64 // 2 ** (scale + layer)
            output = outputs[1 + scale * num_layers + layer]
            assert output.shape == (2, channels[layer], size, size)


def test_vgg16_features_configuration():
    """Verifies the configuration of the VGG-16 feature extractor (random weights).

    Checks
    ------
    - Parameters don't require gradients.
    - Max pooling is replaced by average pooling, unless disabled.
    - An invalid number of layers raises an error.
    """
    features = pretrained_features.VGG16Features(pretrained=False)
    assert not any(p.requires_grad for p in features.parameters())
    modules = list(features.modules())
    assert not any(isinstance(m, nn.MaxPool2d) for m in modules)
    assert any(isinstance(m, nn.AvgPool2d) for m in modules)

    features = pretrained_features.VGG16Features(avg_pooling=False, pretrained=False)
    modules = list(features.modules())
    assert any(isinstance(m, nn.MaxPool2d) for m in modules)
    assert not any(isinstance(m, nn.AvgPool2d) for m in modules)

    for num_layers in [0, 6]:
        with pytest.raises(ValueError):
            pretrained_features.VGG16Features(num_layers=num_layers, pretrained=False)


def test_vgg16_wasserstein_distortion_can_be_called():
    """Tests that VGG16 Wasserstein Distortion can be computed and differentiated."""
    module = wasserstein.VGG16WassersteinDistortion(pretrained=False)
    image_a = torch.rand(1, 3, 64, 64)
    image_b = torch.rand(1, 3, 64, 64, requires_grad=True)
    log2_sigma = torch.full((1, 1, 64, 64), 3.0)

    assert module(image_a, image_a, log2_sigma) == 0.0

    dist = module(image_a, image_b, log2_sigma)
    assert dist > 0.0
    dist.sum().backward()
    assert image_b.grad is not None
    assert torch.all(torch.isfinite(image_b.grad))


def test_vgg16_wasserstein_distortion_image_weight():
    """Verifies that `image_weight` only scales the distortion on the image itself."""
    torch.manual_seed(0)
    base = wasserstein.VGG16WassersteinDistortion(
        num_scales=2, image_weight=1.0, pretrained=False
    )
    weighted = wasserstein.VGG16WassersteinDistortion(
        num_scales=2, image_weight=3.0, pretrained=False
    )
    weighted.load_state_dict(base.state_dict())
    assert weighted.weights == (3.0,) + (1.0,) * 10

    image_a = torch.rand(1, 3, 64, 64)
    image_b = torch.rand(1, 3, 64, 64)
    log2_sigma = torch.full((1, 1, 64, 64), 3.0)
    pixel_dist = wasserstein.multi_wasserstein_distortion(
        [image_a], [image_b], log2_sigma
    )
    torch.testing.assert_close(
        weighted(image_a, image_b, log2_sigma),
        base(image_a, image_b, log2_sigma) + 2.0 * pixel_dist**2 / 3.0,
    )


@pytest.mark.parametrize("size", [(32, 32), (37, 29)])
def test_wasserstein_distortion_wd_map(size):
    """Verifies the distortion map returned when `return_wd_map` is a shape.

    Checks
    ------
    - The maps have shape ``(batch, *requested_shape)``.
    - Their spatial means approximately equal the per-example distortion values.
    - Each map equals the map of the corresponding example computed on its own.
    - They are zero for identical features.
    - With zero sigma, they are the per-pixel squared error summed over channels, scaled
      so that their mean is the distortion.
    - The function raises an error if `return_wd_map` is not a spatial shape.
    """
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(2, 4, *size, generator=generator, dtype=torch.float64)
    features_b = torch.randn(2, 4, *size, generator=generator, dtype=torch.float64)
    log2_sigma = 5 * torch.rand(2, 1, *size, generator=generator, dtype=torch.float64)
    weight = torch.tensor([1.0, 3.0, 0.5, 2.0], dtype=torch.float64)

    dist = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, weight=weight
    )
    for shape in [size, (2 * size[0], 2 * size[1])]:
        wd_map = wasserstein.wasserstein_distortion(
            features_a, features_b, log2_sigma, weight=weight, return_wd_map=shape
        )
        assert wd_map.shape == (2, *shape)
        torch.testing.assert_close(wd_map.mean(dim=(1, 2)), dist, rtol=1e-3, atol=0.0)

    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_b, log2_sigma, weight=weight, return_wd_map=size
    )
    for i in range(2):
        torch.testing.assert_close(
            wd_map[i : i + 1],
            wasserstein.wasserstein_distortion(
                features_a[i : i + 1],
                features_b[i : i + 1],
                log2_sigma[i : i + 1],
                weight=weight,
                return_wd_map=size,
            ),
        )

    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_a, log2_sigma, return_wd_map=size
    )
    torch.testing.assert_close(wd_map, torch.zeros_like(wd_map))

    wd_map = wasserstein.wasserstein_distortion(
        features_a, features_b, torch.zeros_like(log2_sigma), return_wd_map=size
    )
    squared_error = torch.square(features_a - features_b)
    expected = (
        torch.sum(squared_error, dim=1)
        / torch.sqrt(torch.sum(torch.mean(squared_error, dim=(2, 3)), dim=1))[
            :, None, None
        ]
    )
    torch.testing.assert_close(wd_map, expected)

    with pytest.raises(ValueError):
        wasserstein.wasserstein_distortion(
            features_a, features_b, log2_sigma, return_wd_map=(32,)
        )


def test_multi_wasserstein_distortion_wd_map():
    """Verifies the distortion map returned by multi_wasserstein_distortion()."""
    generator = torch.Generator().manual_seed(0)
    shapes = [(2, 3, 64, 48), (2, 8, 32, 24), (2, 16, 16, 12), (2, 16, 15, 11)]
    features_a = [torch.randn(*s, generator=generator) for s in shapes]
    features_b = [torch.randn(*s, generator=generator) for s in shapes]
    log2_sigma = 5 * torch.rand(2, 1, 64, 48, generator=generator)
    weights = [20.0, 1.0, torch.ones(16), 1.0]

    dist = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=weights
    )
    wd_map = wasserstein.multi_wasserstein_distortion(
        features_a, features_b, log2_sigma, weights=weights, return_wd_map=(64, 48)
    )
    assert wd_map.shape == (2, 64, 48)
    torch.testing.assert_close(wd_map.mean(dim=(1, 2)), dist, rtol=1e-3, atol=0.0)


def test_vgg16_wasserstein_distortion_wd_map():
    """Verifies the distortion map returned by VGG16WassersteinDistortion."""
    torch.manual_seed(0)
    module = wasserstein.VGG16WassersteinDistortion(pretrained=False)
    image_a = torch.rand(2, 3, 64, 64)
    image_b = torch.rand(2, 3, 64, 64)
    log2_sigma = torch.full((2, 1, 64, 64), 3.0)

    dist = module(image_a, image_b, log2_sigma)
    wd_map = module(image_a, image_b, log2_sigma, return_wd_map=(64, 64))
    assert wd_map.shape == (2, 64, 64)
    torch.testing.assert_close(wd_map.mean(dim=(1, 2)), dist, rtol=1e-3, atol=0.0)
