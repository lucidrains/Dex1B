#!/usr/bin/env python3
"""
Headless 3D MuJoCo grasp visualization for DexSimple checkpoints on unseen objects.
Renders a 4x4 grid: GT | Raw Sample 1 | +Post-Opt 1 | +Post-Opt 2 (annotated with MuJoCo PASS/FAIL).

Usage:
    uv run scripts/visualize_grasps.py --checkpoint checkpoints/dexsimple_shadowhand_debiased.pt
"""

from __future__ import annotations
import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import fire
import numpy as np
import torch
import mujoco
from PIL import Image, ImageDraw, ImageFont
from einops import rearrange

from Dex1B import (
    DexSimple,
    KinematicChainFK,
    MeshSDF,
    load_obj_submeshes,
    post_optimize,
    compute_contact_ratio,
    MuJoCoGraspValidator,
)
from Dex1B.eval import _extract_hand_subtree_xml, _encode_binary_stl

DISTAL_CONTACT_OFFSETS = {
    'robot0:ffdistal': (0., -0.00705, 0.016),
    'robot0:mfdistal': (0., -0.00705, 0.016),
    'robot0:rfdistal': (0., -0.00705, 0.016),
    'robot0:lfdistal': (0., -0.00705, 0.016),
    'robot0:thdistal': (-0.00918, 0., 0.016),
}

def load_hand_fk(mjcf_path: str | Path) -> KinematicChainFK:
    return KinematicChainFK.from_mjcf(
        mjcf_path = mjcf_path,
        root_body = 'robot0:palm',
        rot_type = '6d',
        spheres_per_capsule = 5,
        distal_contact_offset = DISTAL_CONTACT_OFFSETS,
        palm_center_local = (0.005, -0.0111, 0.045),
        thumb_tip_site = 'robot0:S_thtip',
        middle_tip_site = 'robot0:S_mftip',
    )

def render_grasp_tile(
    pose: torch.Tensor,
    obj_path: str,
    scale: float,
    hand_mjcf_path: str,
    hand_fk: KinematicChainFK,
    width: int = 340,
    height: int = 300,
    azimuth: float = 45.,
    elevation: float = -24.
) -> np.ndarray:
    submeshes = load_obj_submeshes(obj_path)
    subtree, joint_names = _extract_hand_subtree_xml(hand_mjcf_path, root_body = 'robot0:palm')

    for body_el in subtree.iter('body'):
        body_name = body_el.attrib.get('name', '')
        rgba = '0.20 0.78 0.55 1.0' if 'distal' in body_name else ('0.45 0.58 0.72 1.0' if 'palm' in body_name else '0.58 0.70 0.82 1.0')
        for geom_el in body_el.findall('geom'):
            geom_el.attrib['rgba'] = rgba

    root = ET.Element('mujoco', model = 'dex1b_vis')
    ET.SubElement(root, 'compiler', angle = 'radian')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'headlight', ambient = '0.45 0.45 0.45', diffuse = '0.6 0.6 0.6', specular = '0.25 0.25 0.25')
    ET.SubElement(visual, 'rgba', haze = '0.96 0.97 0.99 1')
    ET.SubElement(visual, 'global', offwidth = str(width), offheight = str(height))

    asset_el = ET.SubElement(root, 'asset')
    ET.SubElement(asset_el, 'texture', type = 'skybox', builtin = 'gradient', rgb1 = '0.97 0.98 0.99', rgb2 = '0.90 0.92 0.95', width = '64', height = '64')

    worldbody = ET.SubElement(root, 'worldbody')
    ET.SubElement(worldbody, 'light', pos = '0.4 0.5 0.8', dir = '-0.4 -0.5 -0.8', diffuse = '0.7 0.7 0.7', specular = '0.2 0.2 0.2', directional = 'true')
    ET.SubElement(worldbody, 'light', pos = '-0.5 -0.3 0.5', dir = '0.5 0.3 -0.5', diffuse = '0.35 0.35 0.35', directional = 'true')

    assets: dict[str, bytes] = {}
    obj_body = ET.SubElement(worldbody, 'body', name = 'object', pos = '0 0 0')
    for idx, (verts, faces) in enumerate(submeshes):
        filename = f'obj_{idx}.stl'
        assets[filename] = _encode_binary_stl(verts, faces, scale)
        ET.SubElement(asset_el, 'mesh', name = f'm_{idx}', file = filename)
        ET.SubElement(obj_body, 'geom', type = 'mesh', mesh = f'm_{idx}', rgba = '0.88 0.45 0.24 1.0')

    hand_body = copy.deepcopy(subtree)
    hand_body.insert(0, ET.Element('freejoint', name = 'palm_free'))
    worldbody.append(hand_body)

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding = 'unicode'), assets = assets)
    data = mujoco.MjData(model)

    trans_t, rot_t, joints_t = hand_fk.parse_pose(rearrange(pose.detach().cpu(), 'd -> 1 d'))
    translation = rearrange(trans_t, '1 c -> c').numpy().astype(np.float64)
    rotation = rearrange(rot_t, '1 i j -> i j').numpy().astype(np.float64)
    joints = np.clip(rearrange(joints_t, '1 d -> d').numpy().astype(np.float64), hand_fk.joint_lower.cpu().numpy(), hand_fk.joint_upper.cpu().numpy())

    quat = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(quat, rearrange(rotation, 'i j -> (i j)'))

    palm_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'palm_free')]
    data.qpos[palm_qadr:palm_qadr + 3] = translation
    data.qpos[palm_qadr + 3:palm_qadr + 7] = quat

    for joint_name, joint_val in zip(joint_names, joints):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[model.jnt_qposadr[joint_id]] = joint_val

    mujoco.mj_forward(model, data)

    all_verts = np.concatenate([verts for verts, _ in submeshes], axis = 0) * scale
    obj_center = all_verts.mean(axis = 0)
    obj_radius = float(np.linalg.norm(all_verts - obj_center, axis = 1).max())
    lookat = 0.7 * obj_center + 0.3 * np.clip(translation, obj_center - 0.12, obj_center + 0.12)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = max(0.28, 3. * obj_radius + 0.14)
    camera.azimuth = azimuth
    camera.elevation = elevation

    renderer = mujoco.Renderer(model, height = height, width = width)
    renderer.update_scene(data, camera = camera)
    image = renderer.render()
    renderer.close()
    return image

def render_checkpoint_grid(
    model: DexSimple,
    hand_fk: KinematicChainFK,
    cache: dict,
    mjcf_path: str,
    mesh_dir: str | Path,
    out_path: str | Path,
    device: torch.device,
    num_objects: int = 4,
    post_opt_steps: int = 100,
    post_opt_lr: float = 3e-3,
    post_opt_sdf_w: float = 5000.,
    post_opt_dist_w: float = 8.,
    use_mesh_sdf: bool = True,
    title: str = '',
    seed: int = 7
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    mesh_root = Path(mesh_dir)
    obj_codes = cache['obj_codes']
    obj_points = cache['obj_points'].float()

    seen_categories, chosen_objects = set(), []
    for obj_id in torch.where(cache['is_test_obj'])[0].tolist():
        obj_file = mesh_root / f'{obj_codes[obj_id]}.obj'
        if not obj_file.exists():
            continue
        category = '-'.join(obj_codes[obj_id].split('-')[:2])
        if category in seen_categories and len(chosen_objects) < num_objects:
            continue
        seen_categories.add(category)

        grasp_ids = torch.where(cache['obj_idx'] == obj_id)[0]
        if len(grasp_ids) == 0:
            continue
        grasp_id = grasp_ids[len(grasp_ids) // 2].item()
        chosen_objects.append((obj_id, obj_codes[obj_id], str(obj_file), float(cache['scales'][grasp_id].item()), cache['poses'][grasp_id].float()))
        if len(chosen_objects) >= num_objects:
            break

    hand_fk_cpu = load_hand_fk(mjcf_path)
    validator = MuJoCoGraspValidator(mjcf_path, hand_fk_cpu, root_body = 'robot0:palm')
    model.eval()

    tile_w, tile_h, header_h, col_header_h, footer_h, pad = 340, 300, 48, 30, 34, 8
    col_titles = ('Ground Truth (DexGraspNet)', 'DexSimple (Raw Sample 1)', 'DexSimple + Post-Opt (1)', 'DexSimple + Post-Opt (2)')

    canvas_w = pad + len(col_titles) * (tile_w + pad)
    canvas_h = header_h + col_header_h + len(chosen_objects) * (tile_h + footer_h + pad) + pad
    canvas = Image.new('RGB', (canvas_w, canvas_h), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    banner = title or f'DexSimple Unseen Visual Eval (mode={"debiased" if model.condition_on_local_point_feature else "uncond"})'
    draw.rectangle([0, 0, canvas_w, header_h], fill = (28, 36, 48))
    draw.text((14, 16), banner, fill = (245, 248, 252), font = font)

    for col_idx, col_title in enumerate(col_titles):
        draw.text((pad + col_idx * (tile_w + pad) + 8, header_h + 8), col_title, fill = (30, 35, 45), font = font)

    raw_pass = opt_pass = total_eval = 0

    for row_idx, (obj_id, code, obj_path, scale, gt_pose) in enumerate(chosen_objects):
        points = rearrange(obj_points[obj_id] * scale, 'n c -> 1 n c').to(device)

        with torch.no_grad():
            assoc_a = torch.tensor([100], device = device) if model.condition_on_local_point_feature else None
            assoc_b = torch.tensor([600], device = device) if model.condition_on_local_point_feature else None
            raw_a = rearrange(model.sample(points, assoc_point_indices = assoc_a), '1 1 d -> 1 d')
            raw_b = rearrange(model.sample(points, assoc_point_indices = assoc_b), '1 1 d -> 1 d')

        if use_mesh_sdf:
            mesh_sdf = MeshSDF.from_obj(obj_path, scale = scale)
            sdf_fn = lambda centers, radii, _sdf = mesh_sdf: _sdf.sdf_loss(centers, radii, squared = True, reduce = False).sum()
            points_cpu_batch = points.cpu()
            opt_a, opt_b = (
                post_optimize(
                    raw.cpu(), hand_fk = hand_fk_cpu, surface_points = points_cpu_batch,
                    steps = post_opt_steps, lr = post_opt_lr,
                    distance_loss_weight = post_opt_dist_w, sdf_loss_weight = post_opt_sdf_w,
                    self_penetration_loss_weight = 10., joint_limit_loss_weight = 1., sdf_fn = sdf_fn
                )
                for raw in (raw_a, raw_b)
            )
        else:
            opt_a, opt_b = (
                post_optimize(
                    raw, hand_fk = hand_fk, surface_points = points,
                    steps = post_opt_steps, lr = post_opt_lr,
                    distance_loss_weight = post_opt_dist_w, sdf_loss_weight = post_opt_sdf_w,
                    self_penetration_loss_weight = 10., joint_limit_loss_weight = 5.
                ).cpu()
                for raw in (raw_a, raw_b)
            )

        row_poses = (gt_pose, rearrange(raw_a, '1 d -> d').cpu(), rearrange(opt_a, '1 d -> d'), rearrange(opt_b, '1 d -> d'))
        points_cpu_batch = points.cpu()
        y_top = header_h + col_header_h + row_idx * (tile_h + footer_h + pad)

        for col_idx, pose_col in enumerate(row_poses):
            x_left = pad + col_idx * (tile_w + pad)
            rgb = render_grasp_tile(pose_col, obj_path, scale, mjcf_path, hand_fk_cpu, width = tile_w, height = tile_h, azimuth = 135. if col_idx == 3 else 45.)
            canvas.paste(Image.fromarray(rgb), (x_left, y_top))

            eval_res = validator.evaluate_grasp(pose_col, obj_path, scale, None)
            geom = hand_fk_cpu(rearrange(pose_col, 'd -> 1 d'))
            num_tips, _ = compute_contact_ratio(points_cpu_batch, geom.contact_points, thres_contact = 0.01)
            tips_count = int(num_tips.item())

            if col_idx == 1:
                raw_pass += int(eval_res.success)
                total_eval += 1
            elif col_idx == 2:
                opt_pass += int(eval_res.success)

            badge_color = (26, 135, 72) if eval_res.success else (195, 52, 48)
            status = f'{"PASS" if eval_res.success else "FAIL"} {eval_res.num_directions_held}/6'
            draw.rectangle([x_left, y_top + tile_h, x_left + tile_w, y_top + tile_h + footer_h], fill = (236, 239, 244))
            draw.rectangle([x_left + 4, y_top + tile_h + 4, x_left + 72, y_top + tile_h + 22], fill = badge_color)
            draw.text((x_left + 8, y_top + tile_h + 7), status, fill = (255, 255, 255), font = font)
            draw.text((x_left + 78, y_top + tile_h + 7), f'pen={eval_res.max_penetration_cm:.2f}cm  tips={tips_count}/5', fill = (30, 35, 45), font = font)
            if col_idx == 0:
                draw.text((x_left + 6, y_top + tile_h + 21), f'{code[:30]} (s={scale:.2f})', fill = (90, 95, 105), font = font)

    target = Path(out_path)
    target.parent.mkdir(parents = True, exist_ok = True)
    canvas.save(str(target))
    return {'out_path': str(target), 'raw_pass': raw_pass, 'opt_pass': opt_pass, 'total': total_eval}

def visualize(
    checkpoint: str,
    data: str = 'data/dexgraspnet_cache/dexgraspnet_shadowhand.pt',
    mjcf: str = 'data/dexgraspnet_cache/shadow_hand_robot.xml',
    mesh_dir: str = 'data/dexgraspnet_cache/test_meshes',
    out: str = 'vis/grasp_eval.png',
    num_objects: int = 4,
    post_opt_steps: int = 100,
    use_mesh_sdf: bool = True,
    seed: int = 7
):
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    cache = torch.load(data, map_location = 'cpu', weights_only = False)
    hand_fk = load_hand_fk(mjcf).to(device)
    model, metadata = DexSimple.from_checkpoint(checkpoint, hand_fk = hand_fk, map_location = device)
    model = model.to(device).eval()

    title = f'{Path(checkpoint).name} | mode={metadata.get("mode")} | IWAE K={metadata.get("iwae_k")} | ep={metadata.get("epoch")}'
    stats = render_checkpoint_grid(
        model, hand_fk, cache, mjcf, mesh_dir, out,
        device = device, num_objects = num_objects,
        post_opt_steps = post_opt_steps, use_mesh_sdf = use_mesh_sdf,
        title = title, seed = seed
    )
    print(f'Rendered {stats["out_path"]} (raw {stats["raw_pass"]}/{stats["total"]}, +opt {stats["opt_pass"]}/{stats["total"]})', flush = True)

if __name__ == '__main__':
    fire.Fire(visualize)
