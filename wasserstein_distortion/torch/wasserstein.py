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
"""Implementation of Wasserstein Distortion in PyTorch."""

import math
from collections.abc import Callable, Sequence
from typing import override
import torch
from torch import nn
from torch.nn import functional as F
from . import helpers
from . import pretrained_features

Tensor = torch.Tensor
FeatureExtractor = Callable[[Tensor], Sequence[Tensor]]


def _check_norm(name: str, value: float) -> None:
    """Raises if a norm exponent is not positive and finite."""
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"`{name}` must be positive and finite, but received {value}.")


def compute_multiscale_stats(
    features: Tensor,
    num_levels: int,
) -> tuple[list[Tensor], list[Tensor]]:
    """Computes local mean and variance of a feature tensor."""
    # Filter features and their squares together, which halves the number of calls.
    stacked = torch.stack([features, torch.square(features)])
    means = []
    variances = []
    for i in range(num_levels):
        filtered = helpers.lowpass(stacked)
        m, p = filtered.unbind()
        means.append(m)
        variances.append(p - torch.square(m))
        if i < num_levels - 1:
            stacked = helpers.subsample(filtered, helpers.subsampling_offset(i))
    return means, variances


def wasserstein_distortion(
    features_a: Tensor,
    features_b: Tensor,
    log2_sigma: Tensor,
    *,
    norm_spatial: float = 2.0,
    norm_channels: float = 2.0,
    weight: float | Tensor = 1.0,
    num_levels: int = 5,
    sqrt_grad_limit: float = 1e6,
    return_wd_map: tuple[int, int] | None = None,
    skip_final_root: bool = False,
) -> Tensor:
    """Evaluates Wasserstein Distortion between two feature tensors.

    Parameters
    ----------
    features_a
        Tensor of shape ``(batch, channels, height, width)``. The first feature tensor to
        be compared.
    features_b
        Tensor of shape ``(batch, channels, height, width)``. The second feature tensor to
        be compared.
    log2_sigma
        Tensor of shape ``(batch, 1, height, width)``. The base two logarithm of the sigma
        map, which indicates the amount of summarization in each location. Must have the
        same height and width as the feature tensors.
    norm_spatial
        The exponent :math:`p` of the :math:`L_p` norm taken over spatial locations. Must
        be positive and finite. See Notes.
    norm_channels
        The exponent :math:`q` of the :math:`L_q` norm taken over channels. Must be
        positive and finite. See Notes.
    weight
        Nonnegative scalar or vector of shape ``(channels,)``. Each element weights the
        distortion in the corresponding feature channel before the sum over channels.
        A scalar weight is applied uniformly to all channels.
    num_levels
        The number of multi-scale levels of the feature statistics to compute. Must be
        greater than or equal to the maximum of `log2_sigma` (not checked, to avoid a
        device synchronization).
    sqrt_grad_limit
        Upper limit for the gradient magnitude of the square root applied to the empirical
        feature variance estimates, and of fractional powers taken by the norms, for
        numerical stability.
    return_wd_map
        If ``None``, returns one distortion value per example, of shape ``(batch,)``. If a
        spatial shape ``(height, width)``, returns distortion maps of shape ``(batch,
        height, width)`` instead, which aggregate the distortion across channels and
        multi-scale levels in the same way as the distortion values, but not across space.
        The distortion maps of all multi-scale levels are resized to the given shape
        before being summed. Each channel contributes to the maps in proportion to the
        local contributions to its spatial norm, such that the spatial mean of each map
        approximately equals the corresponding distortion value. Averaging across the
        batch is left to the caller.
    skip_final_root
        If ``True``, omits the final :math:`q`-th root, returning the :math:`q`-th power
        of the distortion instead. This is used internally to combine multiple feature
        tensors. Defaults to ``False``.

    Returns
    -------
    Tensor
        Distortion values of shape ``(batch,)``, or distortion maps of shape ``(batch,
        height, width)`` (if `return_wd_map` is a shape).

    Notes
    -----
    This is a feature-agnostic implementation of the distortion loss used in [1]_. For the
    specific version used in the paper, see `VGG16WassersteinDistortion`. For a
    theoretical introduction to Wasserstein Distortion, refer to [2]_. Please cite these
    papers if you use this code for scientific or research work.

    Let :math:`d_c(x)` be the local Wasserstein distance in channel :math:`c` at location
    :math:`x` (i.e., the square root of the corresponding entry of the multi-scale
    distortion maps), and :math:`w_c` the channel weight. With :math:`p` = `norm_spatial`
    and :math:`q` = `norm_channels`, the distortion of each example is

    .. math:: \\left( \\sum_c \\, w_c \\left( \\operatorname{mean}_x \\, d_c(x)^p
       \\right)^{q/p} \\right)^{1/q},

    i.e., a weighted, mean-normalized composite :math:`L_q`/:math:`L_p` norm. If
    `skip_final_root` is set, the final :math:`q`-th root is omitted and the value is the
    :math:`q`-th power of the norm. For non-integer `log2_sigma`, :math:`d_c(x)^p` is
    linearly interpolated between adjacent multi-scale levels.

    .. [1] J. Ballé, L. Versari, E. Dupont, H. Kim, M. Bauer: "Good, Cheap,
       and Fast: Overfitted Image Compression with Wasserstein Distortion," 2025 IEEE/CVF
       Conf. on Computer Vision and Pattern Recognition (CVPR), 2025.
       https://arxiv.org/abs/2412.00505
    .. [2] Y. Qiu, A. B. Wagner, J. Ballé, L. Theis: "Wasserstein Distortion: Unifying
       Fidelity and Realism," 2024 58th Ann. Conf. on Information Sciences and Systems
       (CISS), 2024. https://arxiv.org/abs/2310.03629
    """
    _check_norm("norm_spatial", norm_spatial)
    _check_norm("norm_channels", norm_channels)
    if features_a.shape != features_b.shape:
        raise ValueError(
            f"`features_a` and `features_b` must have same shape, but received "
            f"{features_a.shape} and {features_b.shape}, respectively."
        )
    if features_a.shape[-2:] != log2_sigma.shape[-2:]:
        raise ValueError(
            f"features and `log2_sigma` must have same spatial shape, but received "
            f"{features_a.shape[-2:]} and {log2_sigma.shape[-2:]}, respectively."
        )
    if return_wd_map is not None and len(return_wd_map) != 2:
        raise ValueError(
            f"`return_wd_map` must be None or a spatial shape (height, width), but "
            f"received {return_wd_map}."
        )
    weight = torch.as_tensor(weight, dtype=features_a.dtype, device=features_a.device)
    if weight.ndim > 1 or (weight.ndim == 1 and weight.shape[0] != features_a.shape[-3]):
        raise ValueError(
            f"`weight` must be a scalar or a vector with one element per channel "
            f"({features_a.shape[-3]}), but received shape {tuple(weight.shape)}."
        )

    means_a, variances_a = compute_multiscale_stats(features_a, num_levels)
    means_b, variances_b = compute_multiscale_stats(features_b, num_levels)

    wd_maps = [torch.square(features_a - features_b)]
    for ma, mb, va, vb in zip(means_a, means_b, variances_a, variances_b):
        # Variance estimates can turn out slightly negative due to numerics. This brings
        # such estimates up to zero, but passes through a useful gradient.
        va = helpers.lower_limit(va, 0.0)
        vb = helpers.lower_limit(vb, 0.0)
        # The square root has unbounded gradients near zero. This limits the gradient to a
        # finite value.
        sa = helpers.safe_sqrt(va, sqrt_grad_limit)
        sb = helpers.safe_sqrt(vb, sqrt_grad_limit)
        wd_maps.append(torch.square(ma - mb) + torch.square(sa - sb))

    # Weight the p-th powers of the distances for each level. The maps contain squared
    # distances, so raising them to the power p/2 yields the p-th power of the distances.
    level_dists = []
    for i, wd_map in enumerate(wd_maps):
        level_weight = F.relu(1 - torch.abs(log2_sigma - i))
        level_dists.append(
            level_weight * helpers.safe_pow(wd_map, norm_spatial / 2, sqrt_grad_limit)
        )
        if 0 < i < len(wd_maps) - 1:
            # The statistics of the next level were subsampled in step `i - 1`.
            log2_sigma = helpers.lowpass(
                log2_sigma, downsample=helpers.subsampling_offset(i - 1)
            )

    # Convert the p-th power of the spatial norm per channel to its q-th power, and
    # apply the channel weights.
    exponent = norm_channels / norm_spatial
    if return_wd_map is None:
        channel_dist = sum(torch.mean(d, dim=(2, 3)) for d in level_dists)
        channel_dist = helpers.safe_pow(channel_dist, exponent, sqrt_grad_limit)  # pyright: ignore[reportArgumentType]
        dist = torch.sum(weight * channel_dist, dim=1)
        if not skip_final_root:
            dist = helpers.safe_pow(dist, 1 / norm_channels, sqrt_grad_limit)
        return dist
    channel_map = sum(
        F.interpolate(d, size=return_wd_map, mode="bilinear", antialias=True)
        for d in level_dists
    )
    if exponent != 1:
        # Scale each channel's map so that its mean is the q-th power of the spatial norm.
        # Since q/p - 1 > -1, flooring the norm at sqrt(tiny) keeps the scale below
        # 1/sqrt(tiny), which is finite. Where the norm is below the floor, the map is
        # (nearly) zero anyway.
        channel_dist = torch.mean(channel_map, dim=(2, 3))  # pyright: ignore[reportArgumentType]
        floor = math.sqrt(torch.finfo(channel_dist.dtype).tiny)
        weight = weight * helpers.safe_pow(
            channel_dist.clamp(min=floor), exponent - 1, sqrt_grad_limit
        )
    dist = torch.sum(weight[..., None, None] * channel_map, dim=1)
    if not skip_final_root:
        # Scale the map so that its mean is the q-th root of the summed value.
        total = torch.mean(dist, dim=(1, 2))
        floor = math.sqrt(torch.finfo(total.dtype).tiny)
        dist = (
            helpers.safe_pow(
                total.clamp(min=floor), 1 / norm_channels - 1, sqrt_grad_limit
            )[..., None, None]
            * dist
        )
    return dist


def multi_wasserstein_distortion(
    features_a: Sequence[Tensor],
    features_b: Sequence[Tensor],
    log2_sigma: Tensor,
    *,
    norm_spatial: float = 2.0,
    norm_channels: float = 2.0,
    weights: Sequence[float | Tensor] | None = None,
    num_levels: int = 5,
    sqrt_grad_limit: float = 1e6,
    return_wd_map: tuple[int, int] | None = None,
    skip_final_root: bool = False,
) -> Tensor:
    """Evaluates Wasserstein Distortion between multiple feature tensors of two images.

    This function accepts more than one feature tensor per image. The tensors don't need
    to be all the same shape, but the nth tensor in `features_a` must have the same shape
    as the nth tensor in `features_b`. The aspect ratio of all the tensors should be
    approximately the same.

    Parameters
    ----------
    features_a
        Multiple feature tensors of shape ``(batch, channels, height, width)``,
        corresponding to the first image to be compared. No feature tensor may be larger
        than the image in either spatial dimension.
    features_b
        Multiple feature tensors of shape ``(batch, channels, height, width)``,
        corresponding to the second image to be compared. No feature tensor may be larger
        than the image in either spatial dimension.
    log2_sigma
        Tensor of shape ``(batch, 1, height, width)``. The base two logarithm of the sigma
        map, which indicates the amount of summarization in each location, in units of
        pixels of the image. It must have the height and width of the image the features
        were computed on. It is resized to the shape of each feature tensor, and rescaled
        to its resolution.
    norm_spatial
        The exponent of the :math:`L_p` norm taken over spatial locations (see
        `wasserstein_distortion`).
    norm_channels
        The exponent of the :math:`L_p` norm taken over channels (see
        `wasserstein_distortion`). The per-tensor distortions are combined into a
        composite norm across feature tensors.
    weights
        One weight per feature tensor. Each weight can be a scalar, or a vector of shape
        ``(channels,)`` which weights each channel of the corresponding feature tensor
        separately (see `wasserstein_distortion`). Scalars and vectors can be mixed. If
        ``None``, all weights are 1.
    num_levels
        The number of multi-scale levels of the feature statistics to compute. Must be
        greater than or equal to the maximum of `log2_sigma`.
    sqrt_grad_limit
        Upper limit for the gradient magnitude of the square root applied to the empirical
        feature variance estimates, and of fractional powers taken by the norms, for
        numerical stability.
    return_wd_map
        If ``None``, returns one distortion value per example, of shape ``(batch,)``. If a
        spatial shape ``(height, width)``, returns distortion maps of shape ``(batch,
        height, width)`` instead, which aggregate the distortion across feature tensors,
        channels and multi-scale levels in the same way as the distortion values, but not
        across space (see `wasserstein_distortion`). A natural choice is the shape of the
        largest feature tensor, or of `log2_sigma`. The spatial mean of each map
        approximately equals the corresponding distortion value. Averaging across the
        batch is left to the caller.
    skip_final_root
        If ``True``, omits the final :math:`q`-th root, returning the :math:`q`-th power
        of the distortion instead. Defaults to ``False``.

    Returns
    -------
    Tensor
        Distortion values of shape ``(batch,)``, or distortion maps of shape ``(batch,
        height, width)`` (if `return_wd_map` is a shape).

    Notes
    -----
    This is a feature-agnostic implementation of the distortion loss used in [1]_. For the
    specific version used in the paper, see `VGG16WassersteinDistortion`. For a
    theoretical introduction to Wasserstein Distortion, refer to [2]_. Please cite these
    papers if you use this code for scientific or research work.

    .. [1] J. Ballé, L. Versari, E. Dupont, H. Kim, M. Bauer: "Good, Cheap,
       and Fast: Overfitted Image Compression with Wasserstein Distortion," 2025 IEEE/CVF
       Conf. on Computer Vision and Pattern Recognition (CVPR), 2025.
       https://arxiv.org/abs/2412.00505
    .. [2] Y. Qiu, A. B. Wagner, J. Ballé, L. Theis: "Wasserstein Distortion: Unifying
       Fidelity and Realism," 2024 58th Ann. Conf. on Information Sciences and Systems
       (CISS), 2024. https://arxiv.org/abs/2310.03629
    """
    if len(features_a) != len(features_b):
        raise ValueError(
            f"`features_a` and `features_b` must have same length, but received "
            f"{len(features_a)} and {len(features_b)}, respectively."
        )
    if weights is None:
        weights = [1.0] * len(features_a)
    elif len(weights) != len(features_a):
        raise ValueError(
            f"`weights` must have the same length as the feature lists, but received "
            f"{len(weights)} and {len(features_a)}, respectively."
        )

    spatial_shape = () if return_wd_map is None else tuple(return_wd_map)
    dist = log2_sigma.new_zeros(log2_sigma.shape[0], *spatial_shape)
    for fa, fb, w in zip(features_a, features_b, weights):
        if fa.shape[-2] > log2_sigma.shape[-2] or fa.shape[-1] > log2_sigma.shape[-1]:
            raise ValueError(
                f"Feature tensors must not be larger than `log2_sigma` in either spatial "
                f"dimension, but received {tuple(fa.shape[-2:])} and "
                f"{tuple(log2_sigma.shape[-2:])}."
            )
        # Resize the sigma map to match the feature tensors.
        ls = F.interpolate(
            log2_sigma, size=fa.shape[-2:], mode="bilinear", antialias=True
        )
        # Rescale sigma to match the feature tensors. For example, if a feature tensor has
        # a very low spatial resolution, we make sigma correspondingly smaller, because
        # each element in the feature tensor covers a larger portion of the image. Since
        # we are in log space, we subtract the log of the size ratio and then cap at zero.
        log_ratio_h = math.log2(log2_sigma.shape[-2] / fa.shape[-2])
        log_ratio_w = math.log2(log2_sigma.shape[-1] / fa.shape[-1])
        mean_log_ratio = (log_ratio_h + log_ratio_w) / 2
        ls = F.relu(ls - mean_log_ratio)
        dist = dist + wasserstein_distortion(
            fa,
            fb,
            ls,
            norm_spatial=norm_spatial,
            norm_channels=norm_channels,
            weight=w,
            num_levels=num_levels,
            sqrt_grad_limit=sqrt_grad_limit,
            return_wd_map=return_wd_map,
            skip_final_root=True,
        )
    if not skip_final_root:
        if return_wd_map is None:
            dist = helpers.safe_pow(dist, 1 / norm_channels, sqrt_grad_limit)
        else:
            # Scale the map so that its mean is the q-th root of the summed value.
            total = torch.mean(dist, dim=(1, 2))
            floor = math.sqrt(torch.finfo(total.dtype).tiny)
            dist = (
                helpers.safe_pow(
                    total.clamp(min=floor), 1 / norm_channels - 1, sqrt_grad_limit
                )[..., None, None]
                * dist
            )
    return dist


class WassersteinDistortion(nn.Module):
    """Wasserstein Distortion between two images, using a pluggable feature extractor.

    The feature extractor can be any callable (typically an `nn.Module`) mapping an image
    tensor to a sequence of feature tensors of shape ``(batch, channels, height, width)``.

    Notes
    -----
    This is a feature-agnostic implementation of the distortion loss used in [1]_. For the
    specific version used in the paper, see `VGG16WassersteinDistortion`. For a
    theoretical introduction to Wasserstein Distortion, refer to [2]_. Please cite these
    papers if you use this code for scientific or research work.

    .. [1] J. Ballé, L. Versari, E. Dupont, H. Kim, M. Bauer: "Good, Cheap,
       and Fast: Overfitted Image Compression with Wasserstein Distortion," 2025 IEEE/CVF
       Conf. on Computer Vision and Pattern Recognition (CVPR), 2025.
       https://arxiv.org/abs/2412.00505
    .. [2] Y. Qiu, A. B. Wagner, J. Ballé, L. Theis: "Wasserstein Distortion: Unifying
       Fidelity and Realism," 2024 58th Ann. Conf. on Information Sciences and Systems
       (CISS), 2024. https://arxiv.org/abs/2310.03629
    """

    def __init__(
        self,
        features: FeatureExtractor,
        *,
        norm_spatial: float = 2.0,
        norm_channels: float = 2.0,
        weights: Sequence[float | Tensor] | None = None,
        num_levels: int = 5,
        sqrt_grad_limit: float = 1e6,
    ):
        """Initializer.

        Parameters
        ----------
        features
            Feature extractor, mapping an image to a sequence of feature tensors. No
            feature tensor may be larger than the image in either spatial dimension.
        norm_spatial
            The exponent of the :math:`L_p` norm taken over spatial locations (see
            `wasserstein_distortion`).
        norm_channels
            The exponent of the :math:`L_p` norm taken over channels (see
            `wasserstein_distortion`).
        weights
            One weight per feature tensor returned by `features`. Each weight can be a
            scalar, or a vector with one element per channel of the corresponding feature
            tensor. If ``None``, all weights are 1.
        num_levels
            The number of multi-scale levels of the feature statistics to compute. Must
            be greater than or equal to the maximum of the `log2_sigma` passed to
            `forward`.
        sqrt_grad_limit
            Upper limit for the gradient magnitude of the square root applied to the
            empirical feature variance estimates, and of fractional powers taken by the
            norms, for numerical stability.
        """
        super().__init__()
        _check_norm("norm_spatial", norm_spatial)
        _check_norm("norm_channels", norm_channels)
        self.features = features
        self.weights = None if weights is None else tuple(weights)
        self.num_levels = num_levels
        self.sqrt_grad_limit = sqrt_grad_limit
        self.norm_spatial = norm_spatial
        self.norm_channels = norm_channels

    @override
    def forward(
        self,
        image_a: Tensor,
        image_b: Tensor,
        log2_sigma: Tensor,
        *,
        return_wd_map: tuple[int, int] | None = None,
        skip_final_root: bool = False,
    ) -> Tensor:
        """Computes the distortion.

        Parameters
        ----------
        image_a
            First image to be compared, in the format expected by the feature extractor.
        image_b
            Second image to be compared, in the format expected by the feature extractor.
        log2_sigma
            Tensor of shape ``(batch, 1, height, width)``. The base two logarithm of the
            sigma map, which indicates the amount of summarization in each location, in
            units of pixels of the images. It must have the same height and width as
            the images.
        return_wd_map
            If ``None``, returns one distortion value per example, of shape ``(batch,)``.
            If a spatial shape ``(height, width)``, returns distortion maps of shape
            ``(batch, height, width)`` instead, which aggregate the distortion in the same
            way as the distortion values, but not across space (see
            `multi_wasserstein_distortion`). A natural choice is the shape of the images.
            The spatial mean of each map approximately equals the corresponding distortion
            value. Averaging across the batch is left to the caller.
        skip_final_root
            If ``True``, omits the final :math:`q`-th root, returning the :math:`q`-th
            power of the distortion instead. Defaults to ``False``.

        Returns
        -------
        Tensor
            Distortion values of shape ``(batch,)``, or distortion maps of shape
            ``(batch, height, width)`` (if `return_wd_map` is a shape).
        """
        if image_a.shape != image_b.shape:
            raise ValueError(
                f"Images must have the same shape, but received {image_a.shape} and "
                f"{image_b.shape}."
            )
        if image_a.shape[-2:] != log2_sigma.shape[-2:]:
            raise ValueError(
                f"`log2_sigma` must have the same height and width as the images, but "
                f"received {tuple(log2_sigma.shape[-2:])} and "
                f"{tuple(image_a.shape[-2:])}, respectively."
            )
        return multi_wasserstein_distortion(
            self.features(image_a),
            self.features(image_b),
            log2_sigma,
            norm_spatial=self.norm_spatial,
            norm_channels=self.norm_channels,
            weights=self.weights,
            num_levels=self.num_levels,
            sqrt_grad_limit=self.sqrt_grad_limit,
            return_wd_map=return_wd_map,
            skip_final_root=skip_final_root,
        )


class VGG16WassersteinDistortion(WassersteinDistortion):
    """VGG-16 Wasserstein Distortion between two images.

    Images are expected to have shape ``(batch, 3, height, width)``, in sRGB colorspace,
    with pixel values linearly scaled to floats in the range [0, 1].

    Notes
    -----
    This is the distortion loss function used in [1]_. For a theoretical introduction to
    Wasserstein Distortion, refer to [2]_. Please cite these papers if you use this code
    for scientific or research work.

    .. [1] J. Ballé, L. Versari, E. Dupont, H. Kim, M. Bauer: "Good, Cheap,
       and Fast: Overfitted Image Compression with Wasserstein Distortion," 2025 IEEE/CVF
       Conf. on Computer Vision and Pattern Recognition (CVPR), 2025.
       https://arxiv.org/abs/2412.00505
    .. [2] Y. Qiu, A. B. Wagner, J. Ballé, L. Theis: "Wasserstein Distortion: Unifying
       Fidelity and Realism," 2024 58th Ann. Conf. on Information Sciences and Systems
       (CISS), 2024. https://arxiv.org/abs/2310.03629
    """

    def __init__(
        self,
        *,
        num_scales: int = 3,
        norm_spatial: float = 2.0,
        norm_channels: float = 2.0,
        image_weight: float | Tensor = 20.0,
        num_levels: int = 5,
        sqrt_grad_limit: float = 1e6,
        pretrained: bool = True,
    ):
        """Initializer.

        Parameters
        ----------
        num_scales
            The number of scales of the image the features should be computed on. The
            image will be downsampled ``num_scales - 1`` times and VGG features computed
            on the original image plus the downsampled versions.
        norm_spatial
            The exponent of the :math:`L_p` norm taken over spatial locations (see
            `wasserstein_distortion`).
        norm_channels
            The exponent of the :math:`L_p` norm taken over channels (see
            `wasserstein_distortion`).
        image_weight
            Weight of the distortion computed on the image itself (i.e., on pixels),
            relative to the VGG feature maps, which each have weight 1. Can be a scalar,
            or a vector of shape ``(3,)`` to weight each color channel separately.
        num_levels
            The number of multi-scale levels of the feature statistics to compute. Must
            be greater than or equal to the maximum of the `log2_sigma` passed to
            `forward`.
        sqrt_grad_limit
            Upper limit for the gradient magnitude of the square root applied to the
            empirical feature variance estimates, and of fractional powers taken by the
            norms, for numerical stability.
        pretrained
            Whether to load pretrained ImageNet weights. If ``False``, the weights are
            randomly initialized, which is useful for unit testing.
        """
        features = pretrained_features.VGG16Features(
            num_scales=num_scales, pretrained=pretrained
        )
        num_vgg_features = num_scales * len(features.layer_names)
        super().__init__(
            features,
            norm_spatial=norm_spatial,
            norm_channels=norm_channels,
            weights=[image_weight] + [1.0] * num_vgg_features,
            num_levels=num_levels,
            sqrt_grad_limit=sqrt_grad_limit,
        )

    @override
    def forward(
        self,
        image_a: Tensor,
        image_b: Tensor,
        log2_sigma: Tensor,
        *,
        return_wd_map: tuple[int, int] | None = None,
        skip_final_root: bool = True,
    ) -> Tensor:
        """Computes the distortion.

        Parameters
        ----------
        image_a
            First image to be compared, in the format expected by the feature extractor.
        image_b
            Second image to be compared, in the format expected by the feature extractor.
        log2_sigma
            Tensor of shape ``(batch, 1, height, width)``. The base two logarithm of the
            sigma map, which indicates the amount of summarization in each location, in
            units of pixels of the images. It must have the same height and width as
            the images.
        return_wd_map
            If ``None``, returns one distortion value per example, of shape ``(batch,)``.
            If a spatial shape ``(height, width)``, returns distortion maps of shape
            ``(batch, height, width)`` instead, which aggregate the distortion in the same
            way as the distortion values, but not across space (see
            `multi_wasserstein_distortion`). A natural choice is the shape of the images.
            The spatial mean of each map approximately equals the corresponding distortion
            value. Averaging across the batch is left to the caller.
        skip_final_root
            If ``True`` (the default), omits the final :math:`q`-th root. This reproduces
            the VGG-16 distortion defined in [1]_. If ``False``, returns the composite
            norm.

        Returns
        -------
        Tensor
            Distortion values of shape ``(batch,)``, or distortion maps of shape
            ``(batch, height, width)`` (if `return_wd_map` is a shape).
        """
        if image_a.shape != image_b.shape:
            raise ValueError(
                f"Images must have the same shape, but received {image_a.shape} and "
                f"{image_b.shape}."
            )
        if image_a.shape[-2:] != log2_sigma.shape[-2:]:
            raise ValueError(
                f"`log2_sigma` must have the same height and width as the images, but "
                f"received {tuple(log2_sigma.shape[-2:])} and "
                f"{tuple(image_a.shape[-2:])}, respectively."
            )
        features_a = self.features(image_a)
        features_b = self.features(image_b)
        assert self.weights is not None
        # Normalize each feature tensor by its number of channels, so that the weighted
        # sum over channels reproduces the mean over channels used in the VGG-16
        # distortion.
        weights = [w / fa.shape[-3] for w, fa in zip(self.weights, features_a)]
        return multi_wasserstein_distortion(
            features_a,
            features_b,
            log2_sigma,
            norm_spatial=self.norm_spatial,
            norm_channels=self.norm_channels,
            weights=weights,
            num_levels=self.num_levels,
            sqrt_grad_limit=self.sqrt_grad_limit,
            return_wd_map=return_wd_map,
            skip_final_root=skip_final_root,
        )
