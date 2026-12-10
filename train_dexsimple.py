#!/usr/bin/env python3
"""
Train DexSimple (IWAE K=4 + PointNet bottleneck self-attention) on DexGraspNet.
Automatically downloads and caches DexGraspNet (~235 MB) if not already present.

Usage:
    uv run train_dexsimple.py
    uv run train_dexsimple.py --mode uncond
"""

from __future__ import annotations
import json
import time
from collections import defaultdict
from pathlib import Path

import fire
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from einops import rearrange, repeat
import einx
from torch_einops_utils import trainable_parameters

from Dex1B import (
    DexSimple,
    PointNet,
    KinematicChainFK,
    compute_penetration,
    compute_contact_ratio,
    compute_joint_entropy,
)

DISTAL_CONTACT_OFFSETS = {
    'robot0:ffdistal': (0., -0.00705, 0.016),
    'robot0:mfdistal': (0., -0.00705, 0.016),
    'robot0:rfdistal': (0., -0.00705, 0.016),
    'robot0:lfdistal': (0., -0.00705, 0.016),
    'robot0:thdistal': (-0.00918, 0., 0.016),
}

def load_hand_fk(mjcf_path: str | Path, spheres_per_capsule: int = 5) -> KinematicChainFK:
    return KinematicChainFK.from_mjcf(
        mjcf_path = mjcf_path,
        root_body = 'robot0:palm',
        rot_type = '6d',
        spheres_per_capsule = spheres_per_capsule,
        distal_contact_offset = DISTAL_CONTACT_OFFSETS,
        palm_center_local = (0.005, -0.0111, 0.045),
        thumb_tip_site = 'robot0:S_thtip',
        middle_tip_site = 'robot0:S_mftip',
    )

def select_device(preference: str = 'auto') -> torch.device:
    if preference != 'auto':
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def build_cloud_groups(
    obj_indices: np.ndarray,
    scales: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    scale_keys = np.round(scales * 1000).astype(np.int32)

    for grasp_idx, (obj_id, scale_key) in enumerate(zip(obj_indices, scale_keys)):
        buckets[(int(obj_id), int(scale_key))].append(grasp_idx)

    group_obj_ids, group_scales, group_members = [], [], []
    for (obj_id, _), members in buckets.items():
        first_member, *_ = members
        group_obj_ids.append(obj_id)
        group_scales.append(float(scales[first_member]))
        group_members.append(np.asarray(members, dtype = np.int64))

    return (
        np.asarray(group_obj_ids, dtype = np.int64),
        np.asarray(group_scales, dtype = np.float32),
        group_members
    )

@torch.no_grad()
def evaluate_validation(
    model: DexSimple,
    hand_fk: KinematicChainFK,
    obj_points: torch.Tensor,
    val_poses: torch.Tensor,
    val_obj_indices: torch.Tensor,
    val_scales: torch.Tensor,
    val_assoc: torch.Tensor,
    device: torch.device,
    num_eval: int = 2048,
    batch_size: int = 128,
    iwae_eval_k: int = 16
) -> dict:
    model.eval()
    num_samples = min(num_eval, len(val_poses))
    eval_indices = torch.linspace(0, len(val_poses) - 1, num_samples).long()

    elbo1_sum = iwae16_sum = mse_sum = kl_sum = sdf_sum = dist_sum = 0.
    total_count = 0
    sampled_pens, sampled_contacts, sampled_joints = [], [], []

    for start in range(0, num_samples, batch_size):
        indices = eval_indices[start:min(start + batch_size, num_samples)]
        batch = len(indices)

        poses = val_poses[indices].to(device)
        points = einx.multiply('b n c, b -> b n c', obj_points[val_obj_indices[indices]].to(device), val_scales[indices].to(device))
        assoc = val_assoc[indices].to(device) if model.condition_on_local_point_feature else None

        loss_elbo1, (mse, kl, sdf, dist, _) = model(
            poses, points, assoc_point_indices = assoc,
            num_importance_samples = 1, return_loss_breakdown = True
        )
        loss_iwae16 = model(poses, points, assoc_point_indices = assoc, num_importance_samples = iwae_eval_k)

        elbo1_sum += float(loss_elbo1.item()) * batch
        iwae16_sum += float(loss_iwae16.item()) * batch
        mse_sum += float(mse.item()) * batch
        kl_sum += float(kl.item()) * batch
        sdf_sum += float(sdf.item()) * batch
        dist_sum += float(dist.item()) * batch
        total_count += batch

        sampled = rearrange(model.sample(points, assoc_point_indices = assoc), 'b 1 d -> b d')
        geometry = hand_fk(sampled)
        num_tips, _ = compute_contact_ratio(points, geometry.contact_points, thres_contact = 0.01)

        sampled_pens.append((compute_penetration(points, geometry) * 100.).cpu())
        sampled_contacts.append(num_tips.float().cpu())
        sampled_joints.append(hand_fk.pose_to_joints(sampled).cpu())

    all_pens = torch.cat(sampled_pens)
    all_contacts = torch.cat(sampled_contacts)
    entropy_mean, entropy_std, _ = compute_joint_entropy(torch.cat(sampled_joints), hand_fk.joint_limits, num_bins = 10000)

    return {
        'val_elbo1': elbo1_sum / total_count,
        'val_iwae16': iwae16_sum / total_count,
        'val_mse': mse_sum / total_count,
        'val_kl': kl_sum / total_count,
        'val_sdf': sdf_sum / total_count,
        'val_dist': dist_sum / total_count,
        'sample_pen_cm': float(all_pens.mean().item()),
        'sample_pen_lt05_pct': float((all_pens < 0.5).float().mean().item() * 100.),
        'sample_tips_lt1cm': float(all_contacts.mean().item()),
        'sample_geom_pass_pct': float(((all_pens < 0.5) & (all_contacts >= 2)).float().mean().item() * 100.),
        'sample_h_mean': entropy_mean,
        'sample_h_std': entropy_std,
    }

def train(
    data: str = 'data/dexgraspnet_cache/dexgraspnet_shadowhand.pt',
    mjcf: str = 'data/dexgraspnet_cache/shadow_hand_robot.xml',
    mode: str = 'debiased',
    out: str = '',
    device: str = 'auto',
    epochs: int = 6,
    steps_per_epoch: int = 600,
    objs_per_batch: int = 24,
    grasps_per_obj: int = 8,
    iwae_k: int = 4,
    encoder_dropout: float = 0.05,
    attn_depth: int = 1,
    num_attn_tokens: int = 32,
    lr: float = 1e-3,
    min_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    kl_weight: float = 2e-4,
    sdf_weight: float = 3000.,
    dist_weight: float = 3.,
    joint_limit_weight: float = 1.,
    self_pen_weight: float = 5.,
    prior_geom_weight: float = 0.,
    root_trans_weight: float = 4.,
    root_rot_weight: float = 2.5,
    train_fraction: float = 1.,
    seed: int = 42,
    log_every: int = 200,
    vis_every: int = 0,
    vis_dir: str = '',
    mesh_dir: str = 'data/dexgraspnet_cache/test_meshes',
):
    assert mode in ('debiased', 'uncond')
    run_config = dict(locals())
    out_path = Path(out or f'checkpoints/dexsimple_shadowhand_{mode}.pt')

    # auto-download and cache DexGraspNet + ShadowHand MJCF if not present

    if not Path(data).exists() or not Path(mjcf).exists():
        from scripts.prepare_dexgraspnet import prepare_dexgraspnet
        print('Dataset cache not found — downloading and preparing DexGraspNet ...', flush = True)
        cache_path, mjcf_path = prepare_dexgraspnet(out_dir = Path(data).parent, seed = seed)
        data, mjcf = str(cache_path), str(mjcf_path)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    torch_device = select_device(device)

    print(f'Loading cache {data} ...', flush = True)
    cache = torch.load(data, map_location = 'cpu', weights_only = False)

    obj_points = cache['obj_points'].float()
    poses = cache['poses'].float()
    obj_indices = cache['obj_idx'].long()
    scales = cache['scales'].float()
    assoc_indices = cache['assoc_pt_idx'].long()
    is_train, is_test = cache['is_train_grasp'], cache['is_test_grasp']

    train_poses, train_obj_indices, train_scales, train_assoc = poses[is_train], obj_indices[is_train], scales[is_train], assoc_indices[is_train]
    val_poses, val_obj_indices, val_scales, val_assoc = poses[is_test], obj_indices[is_test], scales[is_test], assoc_indices[is_test]

    if train_fraction < 1.:
        unique_objs = torch.unique(train_obj_indices).numpy()
        num_keep = max(1, int(round(len(unique_objs) * train_fraction)))
        kept_objs = set(np.random.default_rng(seed).choice(unique_objs, size = num_keep, replace = False).tolist())
        keep_mask = torch.tensor([int(oid) in kept_objs for oid in train_obj_indices.tolist()], dtype = torch.bool)
        train_poses, train_obj_indices, train_scales, train_assoc = (
            tensor[keep_mask] for tensor in (train_poses, train_obj_indices, train_scales, train_assoc)
        )
        print(f'Subsampled training split ({train_fraction * 100:.2f}%): {num_keep} objects, {len(train_poses):,} grasps', flush = True)

    group_obj_ids, group_scales, group_members = build_cloud_groups(train_obj_indices.numpy(), train_scales.numpy())
    num_groups = len(group_obj_ids)
    batch_size = objs_per_batch * grasps_per_obj

    hand_fk = load_hand_fk(mjcf, spheres_per_capsule = 5).to(torch_device)
    assert hand_fk.joint_names == cache['joint_names']

    model = DexSimple(
        dim_pose = hand_fk.dim_pose,
        num_frames = 1,
        dim = 256,
        point_encoder = PointNet(
            dim = 256,
            dim_input = 3,
            embed_dim_hiddens = (64, 128, 1024),
            num_attn_tokens = num_attn_tokens,
            attn_depth = attn_depth,
            attn_heads = 4
        ),
        cvae_dim_hiddens = (256, 512, 256),
        condition_on_local_point_feature = (mode == 'debiased'),
        hand_fk = hand_fk,
        kl_loss_weight = kl_weight,
        sdf_loss_weight = sdf_weight,
        distance_loss_weight = dist_weight,
        joint_limit_loss_weight = joint_limit_weight,
        self_penetration_loss_weight = self_pen_weight,
        prior_geom_loss_weight = prior_geom_weight,
        num_importance_samples = iwae_k,
        encoder_dropout = encoder_dropout
    ).to(torch_device)

    model.set_pose_stats(cache['pose_mean'], cache['pose_std'])
    pose_weights = torch.ones(hand_fk.dim_pose)
    pose_weights[:3] = root_trans_weight
    pose_weights[3:3 + hand_fk.rot_dim] = root_rot_weight
    model.set_pose_loss_weights(pose_weights)

    num_params = sum(param.numel() for param in trainable_parameters(model))
    print(
        f'Device: {torch_device} | Mode: {mode} | IWAE K={iwae_k} (enc_drop={encoder_dropout}) | '
        f'SelfAttn depth={attn_depth} (M={num_attn_tokens}) | Params: {num_params:,} | '
        f'Batch: {objs_per_batch}x{grasps_per_obj}={batch_size}',
        flush = True
    )

    total_steps = steps_per_epoch * epochs
    optimizer = AdamW(model.parameters(), lr = lr, weight_decay = weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max = max(total_steps, 1), eta_min = min_lr)

    out_path.parent.mkdir(parents = True, exist_ok = True)

    cloud_indices = repeat(torch.arange(objs_per_batch, device = torch_device), 'u -> (u g)', g = grasps_per_obj)
    group_obj_ids_tensor = torch.from_numpy(group_obj_ids)
    group_scales_tensor = torch.from_numpy(group_scales)

    history = []
    best_score = -1e9
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running = defaultdict(float)
        num_logged = 0

        group_order, group_cursor = rng.permutation(num_groups), 0

        for step in range(steps_per_epoch):
            global_step = (epoch - 1) * steps_per_epoch + step
            warmup_steps = max(1, int(0.3 * steps_per_epoch))
            model.cvae.kl_loss_weight = kl_weight * min(1., (global_step + 1) / warmup_steps)

            if group_cursor + objs_per_batch > num_groups:
                group_order, group_cursor = rng.permutation(num_groups), 0
            selected_groups = group_order[group_cursor:group_cursor + objs_per_batch]
            group_cursor += objs_per_batch

            batch_grasp_indices = torch.from_numpy(np.concatenate([
                rng.choice(group_members[gid], size = grasps_per_obj, replace = len(group_members[gid]) < grasps_per_obj)
                for gid in selected_groups
            ]))

            unique_points = einx.multiply(
                'u n c, u -> u n c',
                obj_points[group_obj_ids_tensor[selected_groups]].to(torch_device),
                group_scales_tensor[selected_groups].to(torch_device)
            )
            batch_poses = train_poses[batch_grasp_indices].to(torch_device)
            batch_assoc = train_assoc[batch_grasp_indices].to(torch_device) if mode == 'debiased' else None

            optimizer.zero_grad(set_to_none = True)
            loss, (mse, kl, sdf, dist, _) = model(
                batch_poses, unique_points, assoc_point_indices = batch_assoc,
                cloud_indices = cloud_indices, return_loss_breakdown = True
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            scheduler.step()

            running['loss'] += float(loss.item())
            running['mse'] += float(mse.item())
            running['kl'] += float(kl.item())
            running['sdf'] += float(sdf.item())
            running['dist'] += float(dist.item())
            running['ess'] += float(model.cvae.last_ess)
            num_logged += 1

            if (step + 1) % log_every == 0 or (step + 1) == steps_per_epoch:
                grasps_per_sec = ((step + 1) * batch_size) / max(time.perf_counter() - epoch_start, 1e-6)
                current_lr, *_ = scheduler.get_last_lr()
                print(
                    f'Ep {epoch}/{epochs} [{step + 1}/{steps_per_epoch}] '
                    f'loss={running["loss"] / num_logged:.4f} mse={running["mse"] / num_logged:.4f} '
                    f'kl={running["kl"] / num_logged:.2f} sdf={running["sdf"] / num_logged:.5f} '
                    f'dist={running["dist"] / num_logged:.4f} ess={running["ess"] / num_logged:.2f} '
                    f'lr={current_lr:.2e} ({grasps_per_sec:.0f} grasps/s)',
                    flush = True
                )
                running.clear()
                num_logged = 0

        model.cvae.kl_loss_weight = kl_weight
        val_metrics = evaluate_validation(
            model, hand_fk, obj_points, val_poses, val_obj_indices, val_scales, val_assoc, device = torch_device
        )
        epoch_time = time.perf_counter() - epoch_start
        val_metrics.update(epoch = epoch, epoch_time_s = round(epoch_time, 1))
        history.append(val_metrics)

        print(
            f'>>> Ep {epoch} VAL ({epoch_time:.1f}s) | '
            f'IWAE16={val_metrics["val_iwae16"]:.4f} ELBO1={val_metrics["val_elbo1"]:.4f} '
            f'mse={val_metrics["val_mse"]:.4f} kl={val_metrics["val_kl"]:.2f} | '
            f'Sampled: pen={val_metrics["sample_pen_cm"]:.3f}cm '
            f'(<0.5cm: {val_metrics["sample_pen_lt05_pct"]:.1f}%), '
            f'tips<1cm={val_metrics["sample_tips_lt1cm"]:.2f}/5, '
            f'H={val_metrics["sample_h_mean"]:.2f}+/-{val_metrics["sample_h_std"]:.2f}',
            flush = True
        )

        score = -100. * val_metrics['val_iwae16'] + 0.5 * val_metrics['sample_geom_pass_pct']
        if score > best_score:
            best_score = score
            model.save_checkpoint(str(out_path), metadata = {
                'mode': mode,
                'iwae_k': iwae_k,
                'attn_depth': attn_depth,
                'num_attn_tokens': num_attn_tokens,
                'dataset': 'DexGraspNet (ShadowHand, 22 DoF, rot6d, 31D pose)',
                'hand_mjcf': mjcf,
                'rot_type': '6d',
                'joint_names': cache['joint_names'],
                'epoch': epoch,
                'total_epochs': epochs,
                'train_grasps_total': len(train_poses),
                'val_metrics': val_metrics,
                'history': history,
                'args': run_config,
                'elapsed_s': round(time.perf_counter() - start_time, 1),
            })
            print(f'    Saved best checkpoint -> {out_path} (score={score:.2f})', flush = True)

        if vis_every > 0 and (epoch % vis_every == 0 or epoch == epochs):
            from scripts.visualize_grasps import render_checkpoint_grid
            target_vis_dir = Path(vis_dir) if vis_dir else (out_path.parent / 'vis')
            vis_file = target_vis_dir / f'{out_path.stem}_ep{epoch:02d}.png'
            title = (
                f'{out_path.stem} | ep {epoch}/{epochs} | K={iwae_k} | '
                f'IWAE16={val_metrics["val_iwae16"]:.3f} | H={val_metrics["sample_h_mean"]:.2f}'
            )
            stats = render_checkpoint_grid(
                model, hand_fk, cache, mjcf, mesh_dir, vis_file,
                device = torch_device, num_objects = 4, post_opt_steps = 100, title = title, seed = 7
            )
            print(f'    Rendered visual eval -> {stats["out_path"]} (raw {stats["raw_pass"]}/{stats["total"]}, +opt {stats["opt_pass"]}/{stats["total"]})', flush = True)

    out_path.with_suffix('.json').write_text(json.dumps({'best_score': best_score, 'history': history, 'args': run_config}, indent = 2))
    print(f'Done in {(time.perf_counter() - start_time) / 60:.2f} min. Weights: {out_path}', flush = True)

if __name__ == '__main__':
    fire.Fire(train)
