#!/usr/bin/env python3
"""
Dex1B Appendix A benchmark evaluation on held-out unseen DexGraspNet test objects:
  - Held-out IWAE-16 & ELBO-1 variational bounds
  - Penetration (solid-mesh & point-cloud), Tips < 1cm, Ferrari-Canny Q1, 10k-bin Diversity H
  - Real 6-gravity MuJoCo physics SR: GT vs Raw DexSimple vs DexSimple + signed MeshSDF post_optimize

Usage:
    uv run scripts/evaluate_dexsimple.py --checkpoint checkpoints/dexsimple_shadowhand_debiased.pt
"""

from __future__ import annotations
import json
import time
from pathlib import Path

import fire
import numpy as np
import torch
import einx
from einops import rearrange
from torch_einops_utils.shape import size

from Dex1B import (
    DexSimple,
    KinematicChainFK,
    MeshSDF,
    post_optimize,
    compute_penetration,
    compute_contact_ratio,
    compute_q1_score,
    compute_joint_entropy,
    MuJoCoGraspValidator,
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

def eval_poses(
    poses: torch.Tensor,
    points: torch.Tensor,
    normals: torch.Tensor,
    hand_fk: KinematicChainFK,
    device: torch.device,
    batch_size: int = 128
) -> dict:
    pens, contacts, q1_scores = [], [], []

    for start in range(0, len(poses), batch_size):
        end = min(start + batch_size, len(poses))
        batch_poses = poses[start:end].to(device)
        batch_points = points[start:end].to(device)
        batch_normals = normals[start:end].to(device)

        geometry = hand_fk(batch_poses)
        num_tips, _ = compute_contact_ratio(batch_points, geometry.contact_points, thres_contact = 0.01)

        pens.append((compute_penetration(batch_points, geometry) * 100.).cpu())
        contacts.append(num_tips.float().cpu())
        q1_scores.append(compute_q1_score(geometry, batch_points, batch_normals, thres_contact = 0.01).cpu())

    all_pens = torch.cat(pens)
    all_contacts = torch.cat(contacts)
    all_q1 = torch.cat(q1_scores)
    entropy_mean, entropy_std, _ = compute_joint_entropy(hand_fk.pose_to_joints(poses), hand_fk.joint_limits, num_bins = 10000)

    return {
        'pen_cm': float(all_pens.mean().item()),
        'pen_lt05_pct': float((all_pens < 0.5).float().mean().item() * 100.),
        'tips_lt1cm': float(all_contacts.mean().item()),
        'q1_mean': float(all_q1.mean().item()),
        'q1_pos_pct': float((all_q1 > 0.).float().mean().item() * 100.),
        'h_mean': entropy_mean,
        'h_std': entropy_std,
    }

def evaluate(
    checkpoint: str,
    data: str = 'data/dexgraspnet_cache/dexgraspnet_shadowhand.pt',
    mjcf: str = 'data/dexgraspnet_cache/shadow_hand_robot.xml',
    mesh_dir: str = 'data/dexgraspnet_cache/test_meshes',
    device: str = 'auto',
    num_geom_samples: int = 512,
    num_entropy_samples: int = 20000,
    num_mujoco_objs: int = 40,
    samples_per_obj: int = 4,
    post_opt_steps: int = 100,
    post_opt_lr: float = 3e-3,
    post_opt_sdf_w: float = 5000.,
    post_opt_dist_w: float = 8.,
    use_mesh_sdf: bool = True,
    temperature: float = 1.,
    seed: int = 123,
    out_json: str = ''
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch_device = select_device(device)

    cache = torch.load(data, map_location = 'cpu', weights_only = False)
    obj_codes = cache['obj_codes']
    obj_points = cache['obj_points'].float()
    obj_normals = cache['obj_normals'].float()

    hand_fk_cpu = load_hand_fk(mjcf)
    hand_fk = load_hand_fk(mjcf).to(torch_device)
    model, metadata = DexSimple.from_checkpoint(checkpoint, hand_fk = hand_fk, map_location = torch_device)
    model = model.to(torch_device).eval()

    print(
        f'Loaded {checkpoint} (mode={metadata.get("mode")}, K={metadata.get("iwae_k")}, '
        f'attn={metadata.get("attn_depth")}, epoch={metadata.get("epoch")}) on {torch_device}',
        flush = True
    )

    is_test = cache['is_test_grasp']
    test_obj_indices = cache['obj_idx'][is_test].long()
    test_scales = cache['scales'][is_test].float()
    test_poses_gt = cache['poses'][is_test].float()
    test_assoc = cache['assoc_pt_idx'][is_test].long()

    num_geom = min(num_geom_samples, len(test_obj_indices))
    selected = torch.linspace(0, len(test_obj_indices) - 1, num_geom).long()
    geom_obj_ids = test_obj_indices[selected]
    geom_points = einx.multiply('b n c, b -> b n c', obj_points[geom_obj_ids], test_scales[selected])
    geom_normals = obj_normals[geom_obj_ids]
    geom_gt_poses = test_poses_gt[selected]
    geom_assoc_gt = test_assoc[selected]

    raw_chunks = []
    elbo1_sum = iwae16_sum = 0.

    with torch.no_grad():
        for start in range(0, num_geom, 128):
            end = min(start + 128, num_geom)
            batch = end - start
            batch_points = geom_points[start:end].to(torch_device)
            batch_gt = geom_gt_poses[start:end].to(torch_device)
            batch_assoc_gt = geom_assoc_gt[start:end].to(torch_device) if model.condition_on_local_point_feature else None

            elbo1_sum += float(model(batch_gt, batch_points, assoc_point_indices = batch_assoc_gt, num_importance_samples = 1).item()) * batch
            iwae16_sum += float(model(batch_gt, batch_points, assoc_point_indices = batch_assoc_gt, num_importance_samples = 16).item()) * batch

            num_points = size(batch_points, 'b [n] 3')
            rand_assoc = torch.randint(0, num_points, (batch,), device = torch_device) if model.condition_on_local_point_feature else None
            sampled = rearrange(model.sample(batch_points, assoc_point_indices = rand_assoc, temperature = temperature), 'b 1 d -> b d')
            raw_chunks.append(sampled.cpu())

    raw_poses = torch.cat(raw_chunks, dim = 0)
    val_elbo1, val_iwae16 = elbo1_sum / num_geom, iwae16_sum / num_geom
    print(f'Held-out bounds (n={num_geom}): ELBO-1={val_elbo1:.4f}, IWAE-16={val_iwae16:.4f}', flush = True)

    gt_geom_metrics = eval_poses(geom_gt_poses, geom_points, geom_normals, hand_fk, torch_device)
    raw_geom_metrics = eval_poses(raw_poses, geom_points, geom_normals, hand_fk, torch_device)

    # collect unseen test objects with meshes for MuJoCo physics evaluation

    mesh_root = Path(mesh_dir)
    available_objs = [
        (obj_id, mesh_root / f'{obj_codes[obj_id]}.obj')
        for obj_id in torch.where(cache['is_test_obj'])[0].tolist()
        if (mesh_root / f'{obj_codes[obj_id]}.obj').exists()
    ][:num_mujoco_objs]

    mj_paths, mj_scales, mj_points, mj_normals, mj_gt_poses = [], [], [], [], []
    for obj_id, obj_path in available_objs:
        grasp_ids = torch.where(cache['obj_idx'] == obj_id)[0]
        if len(grasp_ids) == 0:
            continue
        chosen = grasp_ids[torch.linspace(0, len(grasp_ids) - 1, min(samples_per_obj, len(grasp_ids))).long()]
        for grasp_id in chosen.tolist():
            scale = float(cache['scales'][grasp_id].item())
            mj_paths.append(str(obj_path))
            mj_scales.append(scale)
            mj_points.append(obj_points[obj_id] * scale)
            mj_normals.append(obj_normals[obj_id])
            mj_gt_poses.append(cache['poses'][grasp_id].float())

    mj_points_tensor = torch.stack(mj_points)
    mj_normals_tensor = torch.stack(mj_normals)
    mj_gt_tensor = torch.stack(mj_gt_poses)
    num_mj = len(mj_points_tensor)

    print(f'Running MuJoCo 6-gravity evaluation on {len(available_objs)} unseen objects ({num_mj} grasps) ...', flush = True)

    with torch.no_grad():
        mj_assoc = torch.randint(0, 1024, (num_mj,), device = torch_device) if model.condition_on_local_point_feature else None
        mj_raw = rearrange(model.sample(mj_points_tensor.to(torch_device), assoc_point_indices = mj_assoc, temperature = temperature), 'b 1 d -> b d')

    opt_start = time.perf_counter()
    if not use_mesh_sdf:
        mj_opt = post_optimize(
            mj_raw, hand_fk = hand_fk, surface_points = mj_points_tensor.to(torch_device),
            steps = post_opt_steps, lr = post_opt_lr,
            distance_loss_weight = post_opt_dist_w, sdf_loss_weight = post_opt_sdf_w,
            self_penetration_loss_weight = 10., joint_limit_loss_weight = 5.
        ).cpu()
    else:
        obj_groups: dict[str, list[int]] = {}
        for idx, path in enumerate(mj_paths):
            obj_groups.setdefault(path, []).append(idx)

        mj_raw_cpu = mj_raw.cpu()
        mj_opt = torch.empty_like(mj_raw_cpu)

        for path, indices in obj_groups.items():
            mesh_sdf = MeshSDF.from_obj(path)
            idx_tensor = torch.tensor(indices, dtype = torch.long)
            scales_tensor = torch.tensor([mj_scales[idx] for idx in indices], dtype = torch.float32)
            sdf_fn = lambda centers, radii, _sdf = mesh_sdf, _s = scales_tensor: _sdf.sdf_loss(centers, radii, scales = _s, squared = True, reduce = False).sum()

            mj_opt[idx_tensor] = post_optimize(
                mj_raw_cpu[idx_tensor], hand_fk = hand_fk_cpu, surface_points = mj_points_tensor[idx_tensor],
                steps = post_opt_steps, lr = post_opt_lr,
                distance_loss_weight = post_opt_dist_w, sdf_loss_weight = post_opt_sdf_w,
                self_penetration_loss_weight = 10., joint_limit_loss_weight = 1.,
                sdf_fn = sdf_fn
            )

    mj_raw = mj_raw.cpu()
    opt_elapsed = time.perf_counter() - opt_start
    sdf_label = 'signed MeshSDF' if use_mesh_sdf else 'unsigned point-sphere'
    print(f'Post-optimization ({post_opt_steps} steps, {sdf_label}, {num_mj} grasps) took {opt_elapsed:.2f}s ({opt_elapsed / num_mj * 1000:.1f} ms/grasp)', flush = True)

    validator = MuJoCoGraspValidator(mjcf, hand_fk_cpu, root_body = 'robot0:palm')

    def run_mujoco(pose_tensor: torch.Tensor, label: str) -> dict:
        eval_start = time.perf_counter()
        results = [validator.evaluate_grasp(pose_tensor[idx], mj_paths[idx], mj_scales[idx], None) for idx in range(num_mj)]
        geom_metrics = eval_poses(pose_tensor, mj_points_tensor, mj_normals_tensor, hand_fk, torch_device)

        held_dirs = np.array([res.num_directions_held for res in results])
        mesh_pens = np.array([res.max_penetration_cm for res in results])
        pc_pens = (compute_penetration(mj_points_tensor, hand_fk_cpu(pose_tensor)) * 100.).numpy()

        sr_mesh = float(np.mean((held_dirs >= 1) & (mesh_pens < 0.5)) * 100.)
        sr_pc = float(np.mean((held_dirs >= 1) & (pc_pens < 0.5)) * 100.)
        held_any = float(np.mean(held_dirs >= 1) * 100.)
        mean_dirs = float(held_dirs.mean())
        mesh_lt05 = float(np.mean(mesh_pens < 0.5) * 100.)

        print(
            f'  [{label:18s}] SR(mesh)={sr_mesh:5.1f}% SR(pc)={sr_pc:5.1f}% (held>=1:{held_any:5.1f}%, dirs={mean_dirs:.2f}/6) | '
            f'Q1={geom_metrics["q1_mean"]:.4f} | MeshPen={mesh_pens.mean():.3f}cm (<0.5:{mesh_lt05:.1f}%) | '
            f'Tips<1cm={geom_metrics["tips_lt1cm"]:.2f}/5',
            flush = True
        )
        return {
            'mujoco_sr_pct': sr_mesh,
            'mujoco_sr_pc_pen_pct': sr_pc,
            'mujoco_held_ge1_pct': held_any,
            'mujoco_mean_dirs': mean_dirs,
            'mujoco_mesh_pen_cm': float(mesh_pens.mean()),
            'mujoco_mesh_pen_lt05_pct': mesh_lt05,
            **geom_metrics,
            'eval_time_s': round(time.perf_counter() - eval_start, 2),
        }

    mj_gt_res = run_mujoco(mj_gt_tensor, 'GT DexGraspNet')
    mj_raw_res = run_mujoco(mj_raw, 'DexSimple (raw)')
    mj_opt_res = run_mujoco(mj_opt, 'DexSimple + Opt')

    # 10,000-bin joint diversity entropy on 20k unseen samples

    num_entropy = min(num_entropy_samples, len(test_obj_indices))
    entropy_indices = torch.linspace(0, len(test_obj_indices) - 1, num_entropy).long()
    entropy_obj_ids = test_obj_indices[entropy_indices]
    entropy_scales = test_scales[entropy_indices]
    gt_h_mean, gt_h_std, _ = compute_joint_entropy(hand_fk_cpu.pose_to_joints(test_poses_gt[entropy_indices]), hand_fk_cpu.joint_limits, num_bins = 10000)

    sampled_joints = []
    with torch.no_grad():
        for start in range(0, num_entropy, 256):
            end = min(start + 256, num_entropy)
            batch_points = einx.multiply('b n c, b -> b n c', obj_points[entropy_obj_ids[start:end]], entropy_scales[start:end]).to(torch_device)
            batch_assoc = torch.randint(0, 1024, (end - start,), device = torch_device) if model.condition_on_local_point_feature else None
            sampled = rearrange(model.sample(batch_points, assoc_point_indices = batch_assoc, temperature = temperature), 'b 1 d -> b d')
            sampled_joints.append(hand_fk.pose_to_joints(sampled).cpu())

    raw_h_mean, raw_h_std, _ = compute_joint_entropy(torch.cat(sampled_joints, dim = 0), hand_fk_cpu.joint_limits, num_bins = 10000)

    summary = {
        'checkpoint': checkpoint,
        'mode': metadata.get('mode'),
        'iwae_k': metadata.get('iwae_k'),
        'attn_depth': metadata.get('attn_depth'),
        'heldout_bounds': {'elbo1': val_elbo1, 'iwae16': val_iwae16},
        'diversity_10k_bins': {'n_samples': num_entropy, 'gt_h_mean': gt_h_mean, 'gt_h_std': gt_h_std, 'raw_h_mean': raw_h_mean, 'raw_h_std': raw_h_std},
        'unseen_geom': {'n_samples': num_geom, 'gt': gt_geom_metrics, 'raw': raw_geom_metrics},
        'unseen_mujoco_physics': {'n_objects': len(available_objs), 'n_grasps': num_mj, 'gt': mj_gt_res, 'raw': mj_raw_res, 'post_opt': mj_opt_res},
    }

    print('\n=== Summary (Unseen Test Split) ===')
    print(f'  Bounds (n={num_geom}): ELBO-1={val_elbo1:.4f} | IWAE-16={val_iwae16:.4f}')
    print(f'  Diversity (n={num_entropy:,}, 10k bins): GT H={gt_h_mean:.2f}+/-{gt_h_std:.2f} | DexSimple H={raw_h_mean:.2f}+/-{raw_h_std:.2f}')

    target_json = out_json or str(Path(checkpoint).with_suffix('.eval.json'))
    Path(target_json).write_text(json.dumps(summary, indent = 2))
    print(f'Saved evaluation report to {target_json}', flush = True)

if __name__ == '__main__':
    fire.Fire(evaluate)
