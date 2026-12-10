from __future__ import annotations
import math
from collections import namedtuple
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, cdist, cat, randn, randn_like, stack
from torch.nn import Module, Linear, LayerNorm, Sequential, ReLU, Dropout, Identity
from torch.optim import Adam

from torch_einops_utils import (
    safe_cat,
    detach_tensor,
    batched_index_select,
    orthogonal_component,
    or_masks,
    maybe,
    temp_eval,
    pack_with_inverse,
    device_dtype,
)
from torch_einops_utils.shape import shape, size, is_shape, assert_shape

from x_transformers import Encoder
from x_mlps_pytorch import MLP

import einx
from einops import rearrange, repeat, einsum, reduce as ein_reduce

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def l2norm(t, dim = -1):
    return F.normalize(t, dim = dim)

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

def maybe_mean(t, should_reduce = True):
    return t.mean() if should_reduce else t

def broadcast_to_batch(vec: Tensor, batch: int) -> Tensor:
    return repeat(vec, 'c -> b c', b = batch) if is_shape(vec, 'c') else vec

def masked_cdist(query: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    distances = cdist(query, target)

    if not exists(mask):
        return distances

    return einx.where('b n, b m n,', mask, distances, torch.finfo(distances.dtype).max)

# hand geometry returned by a hand-specific differentiable forward kinematics
# spheres approximate hand links (~10 per link), contact points are predefined finger pads

HandGeometry = namedtuple('HandGeometry', [
    'sphere_centers',   # (b m 3)
    'sphere_radii',     # (b m) | (m)
    'contact_points',   # (b k 3) | None
    'sphere_link_ids'   # (b m) | (m) | None
], defaults = (None, None))

# losses & energy terms (section III, IV & appendix C)

def simple_sdf_loss(
    surface_points,     # (b n 3)
    hand_points,        # (b m 3)
    hand_point_radius,  # (b m) | (m)
    mask = None,        # (b n) | None
    reduce = True
):
    """point-sphere penetration loss: L_sdf = sum_c max(0, r_c - min_p ||c - p||)^2"""

    closest_dist = masked_cdist(hand_points, surface_points, mask = mask).amin(dim = -1)
    penetration = (hand_point_radius - closest_dist).relu()

    per_sample = einsum(penetration, penetration, 'b m, b m -> b')
    return maybe_mean(per_sample, reduce)

def contact_distance_loss(
    surface_points,     # (b n 3)
    contact_points,     # (b k 3)
    mask = None,        # (b n) | None
    reduce = True
):
    """contact attraction energy: E_D = sum_i min_p ||x_i - p||"""

    closest_dist = masked_cdist(contact_points, surface_points, mask = mask).amin(dim = -1)
    return maybe_mean(ein_reduce(closest_dist, 'b k -> b', 'sum'), reduce)

def smoothness_loss(
    poses,              # (b nf d)
    dt = 1.,
    reduce = True
):
    """trajectory velocity smoothness: E_smooth = sum_t ||(g_t - g_{t-1}) / dt||^2"""

    velocity = poses.diff(dim = 1) / dt
    per_sample = einsum(velocity, velocity, 'b t d, b t d -> b')
    return maybe_mean(per_sample, reduce)

def joint_limit_loss(
    joints,             # (b d)
    joint_limits,       # ((d), (d))
    reduce = True
):
    """joint limit violation: E_J = sum_i (relu(q_i - q_max) + relu(q_min - q_i))"""

    lower, upper = joint_limits
    violation = (joints - upper).relu() + (lower - joints).relu()
    return maybe_mean(ein_reduce(violation, 'b d -> b', 'sum'), reduce)

def self_penetration_loss(
    sphere_centers,             # (b m 3)
    sphere_radii,               # (b m) | (m)
    sphere_link_ids = None,     # (b m) | (m) | None
    exclude_pair_mask = None,   # (m m) bool | None
    reduce = True
):
    """self-penetration energy E_S between spheres on non-adjacent links"""

    distances = cdist(sphere_centers, sphere_centers)
    radii_sum = einx.add('... i, ... j -> ... i j', sphere_radii, sphere_radii)
    overlap = (radii_sum - distances).relu()

    num_spheres = size(sphere_centers, '... [m] 3')
    diagonal = torch.eye(num_spheres, device = sphere_centers.device, dtype = torch.bool)
    same_link = einx.equal('... i, ... j -> ... i j', sphere_link_ids, sphere_link_ids) if exists(sphere_link_ids) else None

    exclude = or_masks((diagonal, same_link, exclude_pair_mask))
    overlap = overlap.masked_fill(exclude, 0.)

    per_sample = 0.5 * ein_reduce(overlap, 'b i j -> b', 'sum')
    return maybe_mean(per_sample, reduce)

def estimate_contact_normals(
    contact_points,     # (b k 3)
    surface_points,     # (b n 3)
    surface_normals,    # (b n 3)
    mask = None         # (b n) | None
):
    """surface normal at the nearest object point for each hand contact point"""

    nearest_indices = masked_cdist(contact_points, surface_points, mask = mask).argmin(dim = -1)
    nearest_normals = batched_index_select(surface_normals, nearest_indices, dim = 1)
    return l2norm(nearest_normals)

def force_closure_loss(
    contact_points,     # (b k 3)
    contact_normals,    # (b k 3)
    squared = True
):
    """differentiable force closure energy E_fc = ||G c|| (appendix C.1)"""

    normals = l2norm(contact_normals)
    net_force = ein_reduce(normals, 'b k c -> b c', 'sum')
    net_torque = ein_reduce(torch.linalg.cross(contact_points, normals, dim = -1), 'b k c -> b c', 'sum')

    wrench = cat((net_force, net_torque), dim = -1)
    if squared:
        return einsum(wrench, wrench, 'b d, b d -> b').mean()

    return wrench.norm(dim = -1).mean()

def task_wrench_space_loss(
    contact_points,             # (b k 3)
    contact_normals,            # (b k 3)
    joint_axis,                 # (b 3) | (3,)
    joint_origin = None,        # (b 3) | (3,) | None
    joint_type = 'revolute',    # 'revolute' | 'prismatic'
    cone_angle_deg = 30.
):
    """task wrench space energy E_tws for revolute and prismatic articulation (section III)"""

    assert joint_type in ('revolute', 'prismatic')
    batch = size(contact_points, '[b] k 3')

    axis = l2norm(broadcast_to_batch(joint_axis, batch))

    relative_contacts = (
        einx.subtract('b k c, b c', contact_points, broadcast_to_batch(joint_origin, batch))
        if exists(joint_origin) else contact_points
    )

    forces = -l2norm(contact_normals)
    net_force = ein_reduce(forces, 'b k c -> b c', 'sum')
    net_torque = ein_reduce(torch.linalg.cross(relative_contacts, forces, dim = -1), 'b k c -> b c', 'sum')

    if joint_type == 'revolute':
        aligned_torque = einsum(net_torque, axis, 'b c, b c -> b')
        perp_torque = orthogonal_component(net_torque, axis)
        perp_energy = einsum(perp_torque, perp_torque, 'b c, b c -> b')
        return ((1. - aligned_torque).relu().square() + perp_energy).mean()

    cos_sim = einsum(net_force, axis, 'b c, b c -> b') / net_force.norm(dim = -1).clamp(min = 1e-6)
    min_cos = math.cos(math.radians(cone_angle_deg))

    cone_violation = (min_cos - cos_sim).relu().square()
    torque_penalty = einsum(net_torque, net_torque, 'b c, b c -> b')
    return (cone_violation + torque_penalty).mean()

# associate a hand pose with the closest front-surface object point along heading v (section III)

def associate_pose_with_object_point(
    palm_center,        # (b 3)
    thumb_tip,          # (b 3)
    middle_finger_tip,  # (b 3)
    points,             # (b n 3)
    mask = None,        # (b n) | None
    ray_angle_deg = 15.
):
    heading = l2norm((thumb_tip + middle_finger_tip) * 0.5 - palm_center)

    relative = einx.subtract('b n c, b c', points, palm_center)
    along_ray = einsum(relative, heading, 'b n c, b c -> b n')
    perp_dist = orthogonal_component(relative, rearrange(heading, 'b c -> b 1 c')).norm(dim = -1)

    invalid = or_masks((along_ray <= 0., ~mask if exists(mask) else None))
    inf = torch.finfo(perp_dist.dtype).max

    in_cone = (~invalid) & (perp_dist <= along_ray * math.tan(math.radians(ray_angle_deg)))
    scores = einx.where(
        'b, b n, b n',
        in_cone.any(dim = -1),
        along_ray.masked_fill(~in_cone, inf),
        perp_dist.masked_fill(invalid, inf)
    )

    # fallback to nearest surface point if no point lies ahead of the palm

    euclidean_dist = relative.norm(dim = -1)
    if exists(mask):
        euclidean_dist = euclidean_dist.masked_fill(~mask, inf)

    scores = einx.where('b, b n, b n', invalid.all(dim = -1), euclidean_dist, scores)
    return scores.argmin(dim = -1)

# inverse-frequency debiased sampling (section III)

def debias_sample(
    counts,             # (n)
    num_samples,
    smoothing = 1.
):
    weights = (counts.float() + smoothing).reciprocal()
    return torch.multinomial(weights, num_samples, replacement = True)

# visual encoders

def _relu_mlp(*dims):
    return Sequential(*(
        layer
        for dim_in, dim_out in zip(dims[:-1], dims[1:])
        for layer in (Linear(dim_in, dim_out), ReLU())
    ))

class PointNet(Module):
    """
    PointNet visual encoder (Table 6: 3 -> 64 -> 128 -> 1024 -> 256) with an optional
    bottleneck self-attention layer over M attentive-pooled part tokens + 1 global token.
    """

    def __init__(
        self,
        dim = 256,
        dim_input = 3,
        embed_dim_hiddens = (64, 128, 1024),
        num_attn_tokens = 32,
        attn_depth = 1,
        attn_heads = 4
    ):
        super().__init__()
        assert len(embed_dim_hiddens) >= 1

        self.dim = dim
        self.num_attn_tokens = num_attn_tokens
        self.attn_depth = attn_depth

        *stem_dims, dim_bottleneck = embed_dim_hiddens

        if stem_dims:
            *_, mid_dim = stem_dims
            self.stem_mlp = _relu_mlp(dim_input, *stem_dims)
            self.bottleneck_mlp = _relu_mlp(mid_dim, dim_bottleneck)
        else:
            mid_dim = dim_bottleneck
            self.stem_mlp = _relu_mlp(dim_input, dim_bottleneck)
            self.bottleneck_mlp = Identity()

        self.global_proj = _relu_mlp(dim_bottleneck, dim)

        # bottleneck self-attention over M part tokens + global token

        if attn_depth > 0 and num_attn_tokens > 0:
            self.to_part_logits = Linear(mid_dim, num_attn_tokens)
            self.to_part_vals = Linear(mid_dim, dim)
            self.part_self_attn = Encoder(
                dim = dim,
                depth = attn_depth,
                heads = attn_heads,
                attn_dim_head = max(dim // attn_heads, 32),
                pre_norm = True
            )
            self.attn_out_gate = Linear(dim, dim)
        else:
            self.part_self_attn = None

        self.local_point_proj = Linear(dim_bottleneck, dim)
        self.local_global_proj = Linear(dim, dim, bias = False)
        self.local_act = ReLU()

    def encode_points(
        self,
        points,         # (u n 3)
        mask = None     # (u n) | None
    ):
        stem_feats = self.stem_mlp(points)
        point_feats = self.bottleneck_mlp(stem_feats)

        masked_feats = einx.where('b n, b n d,', mask, point_feats, max_neg_value(point_feats)) if exists(mask) else point_feats
        global_base = self.global_proj(ein_reduce(masked_feats, 'b n d -> b d', 'max'))

        if not exists(self.part_self_attn):
            return global_base, point_feats

        part_logits = self.to_part_logits(stem_feats)
        if exists(mask):
            part_logits = einx.where('b n, b n m,', mask, part_logits, max_neg_value(part_logits))

        part_tokens = einsum(part_logits.softmax(dim = 1), self.to_part_vals(stem_feats), 'b n m, b n d -> b m d')

        tokens, unpack_tokens = pack_with_inverse((global_base, part_tokens), 'b * d')
        attended_global, _ = unpack_tokens(self.part_self_attn(tokens))

        global_feature = global_base + self.attn_out_gate(attended_global)
        return global_feature, point_feats

    def extract_local_at(
        self,
        global_feature,         # (u d)
        point_feats,            # (u n db)
        assoc_point_indices,    # (b,)
        cloud_indices = None    # (b,) | None
    ):
        if exists(cloud_indices):
            selected_point = point_feats[cloud_indices, assoc_point_indices]
            selected_global = global_feature[cloud_indices]
        else:
            selected_point = batched_index_select(point_feats, assoc_point_indices, dim = 1)
            selected_global = global_feature

        return self.local_act(self.local_point_proj(selected_point) + self.local_global_proj(selected_global))

    def forward(
        self,
        points,         # (b n 3)
        mask = None     # (b n) | None
    ):
        global_feature, point_feats = self.encode_points(points, mask = mask)

        local_features = einx.add(
            'b n d, b d -> b n d',
            self.local_point_proj(point_feats),
            self.local_global_proj(global_feature)
        )
        return global_feature, self.local_act(local_features)

class PointTransformer(Module):
    """optional Point Transformer visual encoder (https://arxiv.org/abs/2312.10035)"""

    def __init__(
        self,
        dim = 256,
        dim_input = 3,
        depth = 2,
        heads = 8,
        dim_head = 64,
        embed_dim_hiddens = (64, 128),
        **encoder_kwargs
    ):
        super().__init__()
        self.to_tokens = MLP(dim_input, *embed_dim_hiddens, dim)
        self.encoder = Encoder(
            dim = dim,
            depth = depth,
            heads = heads,
            attn_dim_head = dim_head,
            **encoder_kwargs
        )

    def forward(
        self,
        points,         # (b n 3)
        mask = None     # (b n) | None
    ):
        local_features = self.encoder(self.to_tokens(points), mask = mask)
        masked = einx.where('b n, b n d,', mask, local_features, max_neg_value(local_features)) if exists(mask) else local_features
        return ein_reduce(masked, 'b n d -> b d', 'max'), local_features

# cvae / iwae (Burda, Grosse, Salakhutdinov ICLR 2016 + Fig. 3 hand encoder)

def _build_norm_mlp(
    dims: tuple[int, ...],
    use_layernorm: bool = True,
    activate_last: bool = False,
    dropout: float = 0.
) -> Sequential:
    layers = []
    num_layers = len(dims) - 1

    for idx, (dim_in, dim_out) in enumerate(zip(dims[:-1], dims[1:]), start = 1):
        layers.append(Linear(dim_in, dim_out))

        if idx == num_layers and not activate_last:
            continue

        if use_layernorm:
            layers.append(LayerNorm(dim_out))

        layers.append(ReLU())

        if dropout > 0.:
            layers.append(Dropout(dropout))

    return Sequential(*layers)

class CVAE(Module):
    """
    Conditional VAE with exact Importance Weighted Autoencoder (Burda et al. 2016) bound.
    K = 1 recovers the standard ELBO; K > 1 tightens log-marginal likelihood via logsumexp.
    """

    def __init__(
        self,
        dim,
        dim_cond = 0,
        dim_hiddens = (256, 512, 256),  # Table 6
        kl_loss_weight = 1e-4,
        num_importance_samples = 1,     # K = 1 -> CVAE, K > 1 -> IWAE
        encoder_dropout = 0.,           # > 0 enables K stochastic encoder passes
        logvar_clamp = (-10., 10.),
        use_layernorm = True,
        embed_input = True
    ):
        super().__init__()
        assert len(dim_hiddens) > 0 and num_importance_samples >= 1

        first_hidden, *_, dim_latent = dim_hiddens

        self.dim = dim
        self.dim_cond = dim_cond
        self.dim_latent = dim_latent
        self.num_importance_samples = num_importance_samples
        self.encoder_dropout = encoder_dropout
        self.logvar_clamp = logvar_clamp
        self.use_layernorm = use_layernorm
        self.embed_input = embed_input and dim_cond > 0

        # Fig. 3 hand parameter encoder balances pose width with point-cloud condition

        if self.embed_input:
            dim_input_embed = first_hidden
            self.input_encoder = _build_norm_mlp(
                (dim, dim_input_embed, dim_input_embed),
                use_layernorm = use_layernorm,
                activate_last = True,
                dropout = encoder_dropout
            )
        else:
            dim_input_embed = dim
            self.input_encoder = None

        self.encode = _build_norm_mlp(
            (dim_input_embed + dim_cond, *dim_hiddens),
            use_layernorm = use_layernorm,
            activate_last = True,
            dropout = encoder_dropout
        )

        self.to_mean_log_variance = Linear(dim_latent, dim_latent * 2)

        self.decode = _build_norm_mlp(
            (dim_latent + dim_cond, *dim_hiddens, dim),
            use_layernorm = use_layernorm,
            activate_last = False
        )

        self.kl_loss_weight = kl_loss_weight
        self.last_ess = 1.

    @property
    def device(self):
        return self.to_mean_log_variance.weight.device

    def encode_and_sample(
        self,
        inp: Tensor,                    # (b d)
        cond: Tensor | None = None,     # (b c) | None
        num_samples: int = 1
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch = size(inp, '[b] d')
        stochastic = num_samples > 1 and self.encoder_dropout > 0. and self.training

        enc_input = repeat(inp, 'b d -> (b k) d', k = num_samples) if stochastic else inp
        enc_cond = maybe(repeat)(cond, 'b c -> (b k) c', k = num_samples) if stochastic else cond

        encoded = self.encode(safe_cat((maybe(self.input_encoder)(enc_input), enc_cond), dim = -1))
        mean, log_var = self.to_mean_log_variance(encoded).chunk(2, dim = -1)
        log_var = log_var.clamp(*self.logvar_clamp)

        if stochastic:
            means, log_vars = (rearrange(t, '(b k) d -> b k d', b = batch, k = num_samples) for t in (mean, log_var))
        else:
            means, log_vars = (repeat(t, 'b d -> b k d', k = num_samples) for t in (mean, log_var))

        latents = means + (0.5 * log_vars).exp() * randn_like(means)
        cond_expanded = maybe(repeat)(cond, 'b c -> (b k) c', k = num_samples)

        decoded = self.decode(safe_cat((rearrange(latents, 'b k d -> (b k) d'), cond_expanded), dim = -1))
        recons = rearrange(decoded, '(b k) d -> b k d', b = batch, k = num_samples)
        return recons, latents, means, log_vars

    def compute_iwae_loss(
        self,
        per_sample_energy: Tensor,  # (b k)
        latents: Tensor,            # (b k dz)
        means: Tensor,              # (b k dz)
        log_vars: Tensor,           # (b k dz)
        iwae_temperature: float | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        num_samples = size(per_sample_energy, 'b [k]')
        beta = max(float(self.kl_loss_weight), 1e-8)
        tau = max(float(default(iwae_temperature, beta)), 1e-8)

        kl_per_sample = 0.5 * ein_reduce(means.square() + log_vars.exp() - log_vars - 1., 'b k d -> b k', 'sum')
        kl_analytical = kl_per_sample.mean()

        if num_samples == 1:
            self.last_ess = 1.
            first_energy, *_ = per_sample_energy.unbind(dim = 1)
            return first_energy.mean() + self.kl_loss_weight * kl_analytical, kl_analytical, torch.ones_like(per_sample_energy)

        # -0.5 * dz * log(2*pi) cancels identically in log p(z) - log q(z|x,c)

        diff = latents - means
        log_p_z = -0.5 * einsum(latents, latents, 'b k d, b k d -> b k')
        log_q_z = -0.5 * (einsum(diff.square(), (-log_vars).exp(), 'b k d, b k d -> b k') + ein_reduce(log_vars, 'b k d -> b k', 'sum'))

        log_weights = -(per_sample_energy + beta * (log_q_z - log_p_z)) / tau
        iwae_loss = (-tau * (torch.logsumexp(log_weights, dim = 1) - math.log(num_samples))).mean()

        with torch.no_grad():
            weights = log_weights.softmax(dim = 1)
            ess = einsum(weights, weights, 'b k, b k -> b').clamp(min = 1e-8).reciprocal().mean()
            self.last_ess = float(ess.item())

        return iwae_loss, kl_analytical, weights

    def sample(
        self,
        cond = None,        # (b c) | None
        batch_size = 1,
        temperature = 1.
    ):
        batch = size(cond, '[b] c') if exists(cond) else batch_size
        latents = randn(batch, self.dim_latent, device = self.device) * temperature
        return self.decode(safe_cat((latents, cond), dim = -1))

    def forward(
        self,
        inp,                        # (b d)
        cond = None,                # (b c) | None
        return_loss = False,
        num_samples: int | None = None
    ):
        num_samples = default(num_samples, self.num_importance_samples)
        recons, latents, means, log_vars = self.encode_and_sample(inp, cond = cond, num_samples = num_samples)

        first_recon, *_ = recons.unbind(dim = 1)
        recon_out = first_recon if num_samples == 1 else recons

        if not return_loss:
            return recon_out

        mse_per_sample = ein_reduce(einx.subtract('b k d, b d -> b k d', recons, inp).square(), 'b k d -> b k', 'mean')
        total_loss, kl_loss, weights = self.compute_iwae_loss(mse_per_sample, latents, means, log_vars)

        mse_loss = einsum(weights.detach(), mse_per_sample, 'b k, b k -> b').mean()
        return total_loss, (mse_loss, kl_loss), recon_out

class DexSimple(Module):
    """
    Section IV - CVAE / IWAE over hand poses g = (T, R, theta) flattened to (nf x dof),
    conditioned on PointNet object features (optional local associated point feature
    and extra conditions per Fig. 3), trained with MSE + IWAE/KL + geometric losses.
    """

    def __init__(
        self,
        dim_pose,
        num_frames = 1,
        dim = 256,
        point_encoder: Module | dict | None = None,
        point_transformer: Module | dict | None = None,
        cvae_dim_hiddens = (256, 512, 256),
        condition_on_local_point_feature = True,
        dim_extra_cond = 0,
        hand_fk: Module | None = None,
        kl_loss_weight = 1e-4,
        sdf_loss_weight = 1e-4,
        distance_loss_weight = 1e-4,
        smoothness_loss_weight = 1e-5,
        joint_limit_loss_weight = 0.,
        self_penetration_loss_weight = 0.,
        prior_geom_loss_weight = 0.,
        num_importance_samples = 1,
        encoder_dropout = 0.
    ):
        super().__init__()
        self.dim_pose = dim_pose
        self.num_frames = num_frames
        self.dim = dim
        self.cvae_dim_hiddens = tuple(cvae_dim_hiddens)
        self.dim_extra_cond = dim_extra_cond
        self.condition_on_local_point_feature = condition_on_local_point_feature
        self.num_importance_samples = num_importance_samples
        self.encoder_dropout = encoder_dropout

        if exists(point_transformer):
            point_encoder = PointTransformer(dim = dim, **point_transformer) if isinstance(point_transformer, dict) else point_transformer
        elif not exists(point_encoder):
            point_encoder = PointNet(dim = dim)
        elif isinstance(point_encoder, dict):
            point_encoder = PointNet(dim = dim, **point_encoder)

        self.point_encoder = point_encoder

        dim_cond = dim * (2 if condition_on_local_point_feature else 1) + dim_extra_cond

        self.cvae = CVAE(
            dim_pose * num_frames,
            dim_cond = dim_cond,
            dim_hiddens = cvae_dim_hiddens,
            kl_loss_weight = kl_loss_weight,
            num_importance_samples = num_importance_samples,
            encoder_dropout = encoder_dropout
        )

        self.hand_fk = hand_fk

        # optional per-dimension pose normalization (identity by default)

        self.register_buffer('pose_mean', torch.zeros(dim_pose))
        self.register_buffer('pose_std', torch.ones(dim_pose))
        self.register_buffer('has_pose_stats', torch.tensor(False))
        self.register_buffer('pose_loss_weights', torch.ones(dim_pose))

        # loss weights

        self.kl_loss_weight = kl_loss_weight
        self.sdf_loss_weight = sdf_loss_weight
        self.distance_loss_weight = distance_loss_weight
        self.smoothness_loss_weight = smoothness_loss_weight
        self.joint_limit_loss_weight = joint_limit_loss_weight
        self.self_penetration_loss_weight = self_penetration_loss_weight
        self.prior_geom_loss_weight = prior_geom_loss_weight

    @property
    def point_transformer(self):
        return self.point_encoder

    def get_config(self) -> dict:
        if isinstance(self.point_encoder, PointNet):
            encoder_type = 'pointnet'
            encoder_kwargs = {
                'num_attn_tokens': self.point_encoder.num_attn_tokens,
                'attn_depth': self.point_encoder.attn_depth,
            }
        elif isinstance(self.point_encoder, PointTransformer):
            encoder_type, encoder_kwargs = 'point_transformer', {}
        else:
            encoder_type, encoder_kwargs = 'custom', {}

        return {
            'dim_pose': self.dim_pose,
            'num_frames': self.num_frames,
            'dim': self.dim,
            'encoder_type': encoder_type,
            'encoder_kwargs': encoder_kwargs,
            'cvae_dim_hiddens': list(self.cvae_dim_hiddens),
            'condition_on_local_point_feature': self.condition_on_local_point_feature,
            'dim_extra_cond': self.dim_extra_cond,
            'kl_loss_weight': self.kl_loss_weight,
            'sdf_loss_weight': self.sdf_loss_weight,
            'distance_loss_weight': self.distance_loss_weight,
            'smoothness_loss_weight': self.smoothness_loss_weight,
            'joint_limit_loss_weight': self.joint_limit_loss_weight,
            'self_penetration_loss_weight': self.self_penetration_loss_weight,
            'prior_geom_loss_weight': self.prior_geom_loss_weight,
            'num_importance_samples': self.num_importance_samples,
            'encoder_dropout': self.encoder_dropout,
        }

    def save_checkpoint(self, path: str, metadata: dict | None = None):
        state = {key: val.detach().cpu() for key, val in self.state_dict().items() if not key.startswith('hand_fk.')}
        torch.save({'config': self.get_config(), 'state_dict': state, 'metadata': default(metadata, {})}, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        hand_fk: Module | None = None,
        map_location = 'cpu'
    ) -> tuple['DexSimple', dict]:
        payload = torch.load(path, map_location = map_location, weights_only = False)
        config = dict(payload['config'])

        encoder_type = config.pop('encoder_type', 'pointnet')
        encoder_kwargs = config.pop('encoder_kwargs', {})
        encoder_cls = PointTransformer if encoder_type == 'point_transformer' else PointNet
        point_encoder = encoder_cls(dim = config['dim'], **encoder_kwargs)

        config['cvae_dim_hiddens'] = tuple(config['cvae_dim_hiddens'])
        model = cls(**config, point_encoder = point_encoder, hand_fk = hand_fk)

        missing, unexpected = model.load_state_dict(payload['state_dict'], strict = False)
        missing = [key for key in missing if not key.startswith('hand_fk.')]
        assert not missing and not unexpected, f'Checkpoint mismatch: missing={missing}, unexpected={unexpected}'
        return model, payload.get('metadata', {})

    def set_pose_loss_weights(self, weights: Tensor):
        assert_shape(weights, 'd', d = self.dim_pose)
        normalized = weights.to(**device_dtype(self.pose_loss_weights))
        self.pose_loss_weights.copy_(normalized / normalized.mean().clamp(min = 1e-8))

    def set_pose_stats(self, mean: Tensor, std: Tensor, min_std: float = 1e-4):
        assert_shape([(mean, 'd'), (std, 'd')], d = self.dim_pose)
        target_dtype = device_dtype(self.pose_mean)
        self.pose_mean.copy_(mean.to(**target_dtype))
        self.pose_std.copy_(std.clamp(min = min_std).to(**target_dtype))
        self.has_pose_stats.fill_(True)

    def normalize_pose(self, pose: Tensor) -> Tensor:
        if not bool(self.has_pose_stats):
            return pose
        return (pose - self.pose_mean) / self.pose_std

    def unnormalize_pose(self, pose: Tensor) -> Tensor:
        if not bool(self.has_pose_stats):
            return pose
        return pose * self.pose_std + self.pose_mean

    def get_condition(
        self,
        points,                     # (b n 3) or (u n 3) with cloud_indices
        mask = None,                # (b n) | (u n) | None
        assoc_point_indices = None, # (b) | None
        extra_cond = None,          # (b dim_extra_cond) | None
        cloud_indices = None        # (b) | None
    ):
        is_pointnet = isinstance(self.point_encoder, PointNet)
        global_unique, point_feats_unique = (
            self.point_encoder.encode_points(points, mask = mask)
            if is_pointnet else self.point_encoder(points, mask = mask)
        )

        global_feature = global_unique[cloud_indices] if exists(cloud_indices) else global_unique
        local_feature = None

        if self.condition_on_local_point_feature:
            assert exists(assoc_point_indices), '`assoc_point_indices` required when conditioning on local point feature'
            if is_pointnet:
                local_feature = self.point_encoder.extract_local_at(global_unique, point_feats_unique, assoc_point_indices, cloud_indices = cloud_indices)
            elif exists(cloud_indices):
                local_feature = point_feats_unique[cloud_indices, assoc_point_indices]
            else:
                local_feature = batched_index_select(point_feats_unique, assoc_point_indices, dim = 1)

        if self.dim_extra_cond > 0:
            assert exists(extra_cond), '`extra_cond` required when `dim_extra_cond > 0`'

        extra = extra_cond if self.dim_extra_cond > 0 else None
        return safe_cat((global_feature, local_feature, extra), dim = -1)

    @torch.no_grad()
    def sample(
        self,
        points,
        mask = None,
        assoc_point_indices = None,
        extra_cond = None,
        cloud_indices = None,
        temperature = 1.
    ):
        cond = self.get_condition(
            points, mask = mask, assoc_point_indices = assoc_point_indices,
            extra_cond = extra_cond, cloud_indices = cloud_indices
        )

        pose = rearrange(self.cvae.sample(cond = cond, temperature = temperature), 'b (nf d) -> b nf d', nf = self.num_frames)
        return self.unnormalize_pose(pose)

    def _geometric_losses(self, poses, points, mask = None, reduce = True):
        batch = size(poses, '[b] d')
        geometry = self.hand_fk(poses)
        zero = poses.new_tensor(0.) if reduce else poses.new_zeros(batch)

        sdf_loss = simple_sdf_loss(points, geometry.sphere_centers, geometry.sphere_radii, mask = mask, reduce = reduce)
        dist_loss = contact_distance_loss(points, geometry.contact_points, mask = mask, reduce = reduce) if exists(geometry.contact_points) else zero

        exclude_mask = getattr(self.hand_fk, 'sphere_exclude_mask', None)
        self_pen_loss = (
            self_penetration_loss(
                geometry.sphere_centers, geometry.sphere_radii, geometry.sphere_link_ids,
                exclude_pair_mask = exclude_mask, reduce = reduce
            ) if self.self_penetration_loss_weight > 0. else zero
        )

        has_limits = self.joint_limit_loss_weight > 0. and hasattr(self.hand_fk, 'joint_limits') and hasattr(self.hand_fk, 'pose_to_joints')
        joint_loss = joint_limit_loss(self.hand_fk.pose_to_joints(poses), self.hand_fk.joint_limits, reduce = reduce) if has_limits else zero

        return sdf_loss, dist_loss, joint_loss, self_pen_loss

    def _weighted_geom_energy(self, sdf_loss, dist_loss, joint_loss, self_pen_loss):
        return (
            sdf_loss * self.sdf_loss_weight +
            dist_loss * self.distance_loss_weight +
            joint_loss * self.joint_limit_loss_weight +
            self_pen_loss * self.self_penetration_loss_weight
        )

    def forward(
        self,
        hand_pose,                  # (b nf d) | (b d)
        points,                     # (b n 3) or (u n 3) with cloud_indices
        mask = None,
        assoc_point_indices = None,
        extra_cond = None,
        cloud_indices = None,
        num_importance_samples: int | None = None,
        return_loss_breakdown = False
    ):
        if is_shape(hand_pose, 'b d'):
            hand_pose = rearrange(hand_pose, 'b d -> b 1 d')

        batch, num_frames = shape(hand_pose, '[b nf] d', nf = self.num_frames)

        num_samples = default(num_importance_samples, self.num_importance_samples)
        flattened_pose = rearrange(self.normalize_pose(hand_pose), 'b nf d -> b (nf d)')

        cond = self.get_condition(
            points, mask = mask, assoc_point_indices = assoc_point_indices,
            extra_cond = extra_cond, cloud_indices = cloud_indices
        )

        # draw K latent samples and decode in parallel

        recons_norm, latents, means, log_vars = self.cvae.encode_and_sample(flattened_pose, cond = cond, num_samples = num_samples)

        dim_flat = size(flattened_pose, 'b [d]')
        pose_weights = repeat(self.pose_loss_weights, 'd -> (nf d)', nf = num_frames)
        pose_error_sq = einx.subtract('b k d, b d -> b k d', recons_norm, flattened_pose).square()
        mse_per_sample = einsum(pose_error_sq, pose_weights, 'b k d, d -> b k') / dim_flat

        recons = self.unnormalize_pose(rearrange(recons_norm, 'b k (nf d) -> b k nf d', nf = num_frames))

        zeros = flattened_pose.new_zeros(batch, num_samples)
        sdf_per_sample = dist_per_sample = smooth_per_sample = joint_per_sample = self_pen_per_sample = zeros

        grasp_points = points[cloud_indices] if exists(cloud_indices) else points
        grasp_mask = mask[cloud_indices] if exists(mask) and exists(cloud_indices) else mask

        if exists(self.hand_fk):
            flat_recons = rearrange(recons, 'b k nf d -> (b k nf) d')
            flat_points = repeat(grasp_points, 'b n c -> (b k nf) n c', k = num_samples, nf = num_frames)
            flat_mask = maybe(repeat)(grasp_mask, 'b n -> (b k nf) n', k = num_samples, nf = num_frames)

            geom_terms = self._geometric_losses(flat_recons, flat_points, flat_mask, reduce = False)
            sdf_per_sample, dist_per_sample, joint_per_sample, self_pen_per_sample = (
                ein_reduce(term, '(b k nf) -> b k', 'mean', b = batch, k = num_samples)
                for term in geom_terms
            )

        if num_frames > 1:
            smooth_per_sample = rearrange(
                smoothness_loss(rearrange(recons, 'b k nf d -> (b k) nf d'), reduce = False),
                '(b k) -> b k', b = batch, k = num_samples
            )

        geom_energy = self._weighted_geom_energy(sdf_per_sample, dist_per_sample, joint_per_sample, self_pen_per_sample)
        per_sample_energy = mse_per_sample + geom_energy + smooth_per_sample * self.smoothness_loss_weight

        total_loss, kl_loss, weights = self.cvae.compute_iwae_loss(per_sample_energy, latents, means, log_vars)

        # optional geometric supervision on prior samples z ~ N(0, I)

        if exists(self.hand_fk) and self.prior_geom_loss_weight > 0. and self.training:
            prior_pose = self.unnormalize_pose(rearrange(self.cvae.sample(cond = cond), 'b (nf d) -> b nf d', nf = num_frames))
            prior_points = repeat(grasp_points, 'b n c -> (b nf) n c', nf = num_frames)
            prior_mask = maybe(repeat)(grasp_mask, 'b n -> (b nf) n', nf = num_frames)

            prior_terms = self._geometric_losses(rearrange(prior_pose, 'b nf d -> (b nf) d'), prior_points, prior_mask, reduce = True)
            total_loss = total_loss + self._weighted_geom_energy(*prior_terms) * self.prior_geom_loss_weight

        if not return_loss_breakdown:
            return total_loss

        detached_weights = weights.detach()
        mse_loss, sdf_loss, dist_loss, smooth_loss = (
            einsum(detached_weights, term, 'b k, b k -> b').mean()
            for term in (mse_per_sample, sdf_per_sample, dist_per_sample, smooth_per_sample)
        )
        return total_loss, (mse_loss, kl_loss, sdf_loss, dist_loss, smooth_loss)

# pose optimization (section III & appendix C.1)

def post_optimize(
    hand_pose,                  # (b d)
    hand_fk,                    # (b d) -> HandGeometry
    surface_points,             # (b n 3)
    mask = None,
    joint_limits = None,
    pose_to_joints = None,
    steps = 100,
    lr = 1e-3,
    distance_loss_weight = 100.,
    sdf_loss_weight = 100.,
    self_penetration_loss_weight = 10.,
    joint_limit_loss_weight = 1.,
    grad_clip = 10.,
    sdf_fn: Callable | None = None,
    task_energy_fn: Callable | None = None
):
    """
    E_post = w_dis * E_dis + w_sdf * E_sdf + w_j * E_j + w_s * E_s (section III).
    Pass `sdf_fn` (e.g. `MeshSDF.sdf_loss`) for exact signed mesh SDF optimization.
    """

    pose_to_joints = default(pose_to_joints, getattr(hand_fk, 'pose_to_joints', lambda pose: pose))
    joint_limits = default(joint_limits, getattr(hand_fk, 'joint_limits', None))
    exclude_mask = getattr(hand_fk, 'sphere_exclude_mask', None)

    pose = detach_tensor(hand_pose, clone = True).requires_grad_()
    optimizer = Adam([pose], lr = lr)

    for _ in range(steps):
        geometry = hand_fk(pose)

        sdf_term = (
            sdf_fn(geometry.sphere_centers, geometry.sphere_radii)
            if exists(sdf_fn)
            else simple_sdf_loss(surface_points, geometry.sphere_centers, geometry.sphere_radii, mask = mask, reduce = False).sum()
        )
        loss = sdf_loss_weight * sdf_term

        if exists(geometry.contact_points):
            loss = loss + distance_loss_weight * contact_distance_loss(surface_points, geometry.contact_points, mask = mask, reduce = False).sum()

        if exists(task_energy_fn):
            loss = loss + task_energy_fn(geometry)

        loss = loss + self_penetration_loss_weight * self_penetration_loss(
            geometry.sphere_centers, geometry.sphere_radii, geometry.sphere_link_ids,
            exclude_pair_mask = exclude_mask, reduce = False
        ).sum()

        if exists(joint_limits):
            loss = loss + joint_limit_loss_weight * joint_limit_loss(pose_to_joints(pose), joint_limits, reduce = False).sum()

        optimizer.zero_grad()
        loss.backward()

        # per-grasp gradient clipping so one outlier grasp cannot starve the batch

        if exists(grad_clip) and exists(pose.grad):
            grad_norm = pose.grad.norm(dim = -1, keepdim = True).clamp(min = 1e-8)
            pose.grad.mul_((grad_clip / grad_norm).clamp(max = 1.))

        optimizer.step()

    return pose.detach()

def optimize_grasp(
    init_pose,
    hand_fk,
    surface_points,
    surface_normals,
    mask = None,
    steps = 500,
    lr = 5e-3,
    fc_loss_weight = 1.,
    **opt_kwargs
):
    """E_grasp = E_fc + w_dis * E_dis + w_sdf * E_sdf + w_j * E_j + w_s * E_s"""

    def force_closure_term(geometry):
        if not exists(geometry.contact_points):
            return surface_points.new_tensor(0.)
        normals = estimate_contact_normals(geometry.contact_points, surface_points, surface_normals, mask = mask)
        return fc_loss_weight * force_closure_loss(geometry.contact_points, normals)

    return post_optimize(
        init_pose, hand_fk, surface_points,
        mask = mask, steps = steps, lr = lr,
        task_energy_fn = force_closure_term, **opt_kwargs
    )

def optimize_articulation(
    init_pose,
    hand_fk,
    surface_points,
    surface_normals,
    joint_axis,
    joint_origin = None,
    joint_type = 'revolute',
    mask = None,
    steps = 500,
    lr = 5e-3,
    tws_loss_weight = 1.,
    **opt_kwargs
):
    """E_arti = E_tws + w_dis * E_dis + w_sdf * E_sdf + w_j * E_j + w_s * E_s"""

    def task_wrench_term(geometry):
        if not exists(geometry.contact_points):
            return surface_points.new_tensor(0.)
        normals = estimate_contact_normals(geometry.contact_points, surface_points, surface_normals, mask = mask)
        return tws_loss_weight * task_wrench_space_loss(
            geometry.contact_points, normals,
            joint_axis = joint_axis, joint_origin = joint_origin, joint_type = joint_type
        )

    return post_optimize(
        init_pose, hand_fk, surface_points,
        mask = mask, steps = steps, lr = lr,
        task_energy_fn = task_wrench_term, **opt_kwargs
    )

# motion planning as optimization (section III & appendix C.2–C.3)

def plan_reaching_trajectory(
    start_pose,             # (b d)
    goal_pose,              # (b d)
    hand_fk,
    scene_points,           # (b n 3)
    mask = None,
    num_steps = 20,
    opt_steps = 100,
    lr = 1e-2,
    dt = 1.,
    smoothness_loss_weight = 10.,
    sdf_loss_weight = 100.,
    self_penetration_loss_weight = 10.,
    joint_limit_loss_weight = 1.,
    joint_limits = None,
    pose_to_joints = None
):
    assert num_steps >= 2
    pose_to_joints = default(pose_to_joints, getattr(hand_fk, 'pose_to_joints', lambda pose: pose))
    joint_limits = default(joint_limits, getattr(hand_fk, 'joint_limits', None))
    exclude_mask = getattr(hand_fk, 'sphere_exclude_mask', None)

    alphas = rearrange(torch.linspace(0., 1., num_steps, **device_dtype(start_pose)), 't -> 1 t 1')
    start_frame, goal_frame = (rearrange(detach_tensor(pose, clone = True), 'b d -> b 1 d') for pose in (start_pose, goal_pose))
    init_trajectory = (1. - alphas) * start_frame + alphas * goal_frame

    if num_steps == 2 or opt_steps <= 0:
        return init_trajectory

    mid_poses = init_trajectory[:, 1:-1].clone().requires_grad_()
    optimizer = Adam([mid_poses], lr = lr)

    num_mid = num_steps - 2
    mid_points = repeat(scene_points, 'b n c -> (b nf) n c', nf = num_mid)
    mid_mask = maybe(repeat)(mask, 'b n -> (b nf) n', nf = num_mid)

    for _ in range(opt_steps):
        trajectory = cat((start_frame, mid_poses, goal_frame), dim = 1)
        flat_mid = rearrange(mid_poses, 'b t d -> (b t) d')
        geometry = hand_fk(flat_mid)

        loss = (
            smoothness_loss_weight * smoothness_loss(trajectory, dt = dt) +
            sdf_loss_weight * simple_sdf_loss(mid_points, geometry.sphere_centers, geometry.sphere_radii, mask = mid_mask) +
            self_penetration_loss_weight * self_penetration_loss(
                geometry.sphere_centers, geometry.sphere_radii, geometry.sphere_link_ids, exclude_pair_mask = exclude_mask
            )
        )

        if exists(joint_limits):
            loss = loss + joint_limit_loss_weight * joint_limit_loss(pose_to_joints(flat_mid), joint_limits)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return cat((start_frame, mid_poses.detach(), goal_frame), dim = 1)

def generate_lifting_trajectory(
    start_pose,
    grasp_pose,
    hand_fk,
    scene_points,
    mask = None,
    reach_steps = 20,
    lift_steps = 15,
    lift_height = 0.4,
    joint_overshoot = 0.05,
    reach_opt_steps = 50
):
    """3-stage lifting trajectory (appendix C.3): reach -> squeeze overshoot -> lift +Z"""

    reach_traj = plan_reaching_trajectory(
        start_pose, grasp_pose, hand_fk = hand_fk, scene_points = scene_points,
        mask = mask, num_steps = reach_steps, opt_steps = reach_opt_steps
    )

    rot_dim = getattr(hand_fk, 'rot_dim', 6)
    num_joints = max(size(grasp_pose, 'b [d]') - 3 - rot_dim, 0)
    translation, rotation, joints = grasp_pose.split((3, rot_dim, num_joints), dim = -1)

    if num_joints > 0:
        joints = joints + joint_overshoot
        if hasattr(hand_fk, 'joint_limits'):
            joints = joints.clamp(*hand_fk.joint_limits)

    squeezed = cat((translation, rotation, joints), dim = -1)

    lift_offset = torch.tensor((0., 0., lift_height), **device_dtype(grasp_pose))
    lifted = cat((translation + lift_offset, rotation, joints), dim = -1)

    alphas = rearrange(torch.linspace(0., 1., lift_steps, **device_dtype(grasp_pose)), 't -> 1 t 1')
    lift_traj = (1. - alphas) * rearrange(squeezed, 'b d -> b 1 d') + alphas * rearrange(lifted, 'b d -> b 1 d')

    return cat((reach_traj, lift_traj), dim = 1)

def generate_articulation_trajectory(
    start_pose,
    grasp_pose,
    hand_fk,
    scene_points,
    joint_axis,
    joint_origin = None,
    joint_type = 'revolute',
    target_delta = 0.5,
    mask = None,
    reach_steps = 20,
    arti_steps = 15,
    reach_opt_steps = 50
):
    """3-stage articulation trajectory (appendix C.3): reach -> articulate along joint axis"""

    from Dex1B.kinematics import axis_angle_to_matrix, ortho6d_to_matrix, matrix_to_ortho6d, euler_xyz_to_matrix, matrix_to_euler_xyz

    reach_traj = plan_reaching_trajectory(
        start_pose, grasp_pose, hand_fk = hand_fk, scene_points = scene_points,
        mask = mask, num_steps = reach_steps, opt_steps = reach_opt_steps
    )

    if arti_steps <= 1:
        return reach_traj

    batch, dim_pose = shape(grasp_pose, 'b d')
    target_dtype = device_dtype(grasp_pose)

    axis = l2norm(broadcast_to_batch(joint_axis.to(**target_dtype), batch))
    origin = broadcast_to_batch(joint_origin.to(**target_dtype), batch) if exists(joint_origin) else torch.zeros(batch, 3, **target_dtype)

    rot_type = getattr(hand_fk, 'rot_type', '6d')
    rot_dim = 6 if rot_type == '6d' else 3
    num_joints = dim_pose - 3 - rot_dim

    init_trans, init_rot_raw, init_joints = grasp_pose.split((3, rot_dim, num_joints), dim = -1)
    init_rot_mat = ortho6d_to_matrix(init_rot_raw) if rot_type == '6d' else euler_xyz_to_matrix(init_rot_raw, intrinsic = (rot_type == 'euler_intrinsic'))

    _, *deltas = torch.linspace(0., target_delta, arti_steps, **target_dtype).unbind(dim = 0)
    frames = []

    for delta in deltas:
        if joint_type == 'prismatic':
            trans, rot_raw = init_trans + delta * axis, init_rot_raw
        else:
            delta_rot = axis_angle_to_matrix(axis, delta)
            trans = origin + einsum(delta_rot, init_trans - origin, 'b r c, b c -> b r')
            rot_mat = einsum(delta_rot, init_rot_mat, 'b r k, b k c -> b r c')
            rot_raw = matrix_to_ortho6d(rot_mat) if rot_type == '6d' else matrix_to_euler_xyz(rot_mat, intrinsic = (rot_type == 'euler_intrinsic'))

        frames.append(cat((trans, rot_raw, init_joints), dim = -1))

    return cat((reach_traj, stack(frames, dim = 1)), dim = 1)

# iterative data generation engine (section III & fig. 2)

class IterativeDataEngine:
    """
    Tracks per-object and per-point action histograms, debias-samples underrepresented
    objects and surface points, refines proposals with post_optimize, and filters via critic.
    """

    def __init__(
        self,
        model: DexSimple,
        hand_fk: Module,
        num_objects: int,
        num_points: int = 1024,
        simulator_critic: Callable | None = None
    ):
        self.model = model
        self.hand_fk = hand_fk
        self.simulator_critic = simulator_critic

        self.object_counts = torch.zeros(num_objects, dtype = torch.long)
        self.point_counts = torch.zeros(num_objects, num_points, dtype = torch.long)

    @torch.no_grad()
    def register_demonstrations(
        self,
        object_indices: Tensor,
        poses: Tensor,
        object_points: Tensor
    ):
        num_objects = size(object_points, '[o] n 3')
        num_poses = size(poses, '[b] d')
        points = object_points[object_indices] if num_objects != num_poses else object_points
        palm, thumb, middle = self.hand_fk.get_heading_keypoints(poses)

        assoc_points = associate_pose_with_object_point(palm, thumb, middle, points).cpu()
        obj_indices = object_indices.cpu().long()
        ones = torch.ones_like(obj_indices)

        self.object_counts.scatter_add_(0, obj_indices, ones)
        self.point_counts.index_put_((obj_indices, assoc_points), ones, accumulate = True)

    def propose_and_refine(
        self,
        object_points: Tensor,
        num_samples: int,
        temperature: float = 1.,
        post_opt_steps: int = 100,
        post_opt_lr: float = 1e-3,
        batch_size: int = 64,
        device = None,
        **post_opt_kwargs
    ):
        device = default(device, self.model.cvae.device)

        sampled_obj_indices = debias_sample(self.object_counts, num_samples)
        point_weights = (self.point_counts[sampled_obj_indices].float() + 1.).reciprocal()
        sampled_point_indices = rearrange(torch.multinomial(point_weights, 1), 'n 1 -> n')

        refined_chunks = []

        with temp_eval(self.model):
            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                batch_points = object_points[sampled_obj_indices[start:end]].to(device)
                batch_assoc = sampled_point_indices[start:end].to(device) if self.model.condition_on_local_point_feature else None

                sampled = self.model.sample(batch_points, assoc_point_indices = batch_assoc, temperature = temperature)
                pose = rearrange(sampled, 'b 1 d -> b d') if is_shape(sampled, 'b 1 d') else sampled

                if post_opt_steps > 0:
                    pose = post_optimize(
                        pose, hand_fk = self.hand_fk, surface_points = batch_points,
                        steps = post_opt_steps, lr = post_opt_lr, **post_opt_kwargs
                    )

                refined_chunks.append(pose.cpu())

        refined_poses = cat(refined_chunks, dim = 0)
        keep_mask = (
            torch.as_tensor(self.simulator_critic(sampled_obj_indices, refined_poses), dtype = torch.bool)
            if exists(self.simulator_critic) else None
        )

        accepted_obj, accepted_poses, accepted_pts = (
            tensor[keep_mask] if exists(keep_mask) else tensor
            for tensor in (sampled_obj_indices, refined_poses, sampled_point_indices)
        )

        if size(accepted_poses, '[b] d') > 0:
            self.register_demonstrations(accepted_obj, accepted_poses.to(device), object_points.to(device))

        return accepted_obj, accepted_poses, accepted_pts
