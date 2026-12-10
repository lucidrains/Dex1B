#!/usr/bin/env python3
"""
Download and preprocess DexGraspNet (5,355 objects, 1.32M grasps) + MIT-licensed
Gymnasium-Robotics ShadowHand MJCF into a compact ~235 MB cache.

Usage:
    uv run scripts/prepare_dexgraspnet.py
"""

from __future__ import annotations
import io
import subprocess
import tarfile
import time
from pathlib import Path

import fire
import numpy as np
import torch
import einx
from einops import rearrange

from Dex1B import associate_pose_with_object_point, KinematicChainFK

DGN_BASE_URL = 'https://mirrors.pku.edu.cn/dl-release/DexGraspNet-ICRA2023'
GYM_ROBOTICS_HAND_URL = 'https://raw.githubusercontent.com/Farama-Foundation/Gymnasium-Robotics/main/gymnasium_robotics/envs/assets/hand/robot.xml'
GYM_ROBOTICS_LICENSE_URL = 'https://raw.githubusercontent.com/Farama-Foundation/Gymnasium-Robotics/main/gymnasium_robotics/envs/assets/LICENSE.md'

DISTAL_CONTACT_OFFSETS = {
    'robot0:ffdistal': (0., -0.00705, 0.016),
    'robot0:mfdistal': (0., -0.00705, 0.016),
    'robot0:rfdistal': (0., -0.00705, 0.016),
    'robot0:lfdistal': (0., -0.00705, 0.016),
    'robot0:thdistal': (-0.00918, 0., 0.016),
}

def load_shadow_hand_fk(mjcf_path: str | Path, spheres_per_capsule: int = 5) -> KinematicChainFK:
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

def parse_obj_and_sample_points(
    raw_bytes: bytes,
    num_points: int = 1024,
    rng: np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    rng = rng or np.random.default_rng(0)
    verts, faces = [], []

    for line in raw_bytes.decode('utf-8', errors = 'ignore').splitlines():
        if line.startswith('v '):
            parts = line.split()
            if len(parts) >= 4:
                _, vx, vy, vz, *_ = parts
                verts.append((float(vx), float(vy), float(vz)))
        elif line.startswith('f '):
            tokens = line.split()[1:]
            if len(tokens) < 3:
                continue
            first, *rest = (int(tok.split('/')[0]) - 1 for tok in tokens)
            faces.extend((first, a, b) for a, b in zip(rest[:-1], rest[1:]))

    if len(verts) < 3 or not faces:
        return None

    vertices = np.asarray(verts, dtype = np.float32)
    face_indices = np.asarray(faces, dtype = np.int64)
    if face_indices.min() < 0:
        face_indices = np.where(face_indices < 0, face_indices + len(vertices), face_indices)

    idx0, idx1, idx2 = rearrange(face_indices, 'f three -> three f')
    v0, v1, v2 = vertices[idx0], vertices[idx1], vertices[idx2]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = np.linalg.norm(cross, axis = -1)
    total_area = float(areas.sum())

    if total_area <= 1e-12:
        return None

    probs = areas / total_area
    face_normals = einx.divide('f c, f -> f c', cross, np.clip(areas, 1e-12, None))

    chosen = rng.choice(len(face_indices), size = num_points, p = probs)
    sqrt_u = np.sqrt(rng.random((num_points, 1), dtype = np.float32))
    v_rand = rng.random((num_points, 1), dtype = np.float32)

    points = (1. - sqrt_u) * v0[chosen] + sqrt_u * (1. - v_rand) * v1[chosen] + sqrt_u * v_rand * v2[chosen]
    return points.astype(np.float32), face_normals[chosen].astype(np.float32)

def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents = True, exist_ok = True)
    print(f'Downloading {url} -> {destination} ...', flush = True)
    subprocess.run(['curl', '-L', '-C', '-', '--progress-bar', '-o', str(destination), url], check = True)

def euler_sxyz_to_rot6d_batch(eulers: np.ndarray) -> np.ndarray:
    rx, ry, rz = rearrange(eulers, 'n three -> three n')
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    return np.stack((
        cz * cy, sz * cy, -sy,
        cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx,
    ), axis = -1).astype(np.float32)

def prepare_dexgraspnet(
    out_dir: str | Path = 'data/dexgraspnet_cache',
    num_points: int = 1024,
    test_ratio: float = 0.21,
    num_test_meshes: int = 100,
    seed: int = 42,
    keep_archives: bool = False
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)

    mjcf_path = out_dir / 'shadow_hand_robot.xml'
    if not mjcf_path.exists():
        download_file(GYM_ROBOTICS_HAND_URL, mjcf_path)
        download_file(GYM_ROBOTICS_LICENSE_URL, out_dir / 'SHADOW_HAND_LICENSE.md')

    cache_path = out_dir / 'dexgraspnet_shadowhand.pt'
    if cache_path.exists():
        return cache_path, mjcf_path

    hand_fk = load_shadow_hand_fk(mjcf_path)
    joint_names = hand_fk.joint_names

    start_time = time.perf_counter()
    grasps_tar = out_dir / 'dexgraspnet.tar.gz'
    meshes_tar = out_dir / 'meshdata.tar.gz'

    if not grasps_tar.exists():
        download_file(f'{DGN_BASE_URL}/dexgraspnet.tar.gz', grasps_tar)
    if not meshes_tar.exists():
        download_file(f'{DGN_BASE_URL}/meshdata.tar.gz', meshes_tar)

    print('Streaming grasps from dexgraspnet.tar.gz ...', flush = True)
    obj_codes: list[str] = []
    obj_code_to_idx: dict[str, int] = {}
    pose_chunks, obj_idx_chunks, scale_chunks = [], [], []

    with tarfile.open(grasps_tar, 'r:gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.npy'):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            records = np.load(io.BytesIO(handle.read()), allow_pickle = True)
            if len(records) == 0:
                continue

            code = Path(member.name).stem
            obj_id = len(obj_codes)
            obj_codes.append(code)
            obj_code_to_idx[code] = obj_id

            num_records = len(records)
            trans = np.empty((num_records, 3), dtype = np.float32)
            eulers = np.empty((num_records, 3), dtype = np.float32)
            joints = np.empty((num_records, len(joint_names)), dtype = np.float32)
            scales = np.empty((num_records,), dtype = np.float32)

            for idx, item in enumerate(records):
                qpos = item['qpos']
                trans[idx] = (qpos['WRJTx'], qpos['WRJTy'], qpos['WRJTz'])
                eulers[idx] = (qpos['WRJRx'], qpos['WRJRy'], qpos['WRJRz'])
                joints[idx] = [qpos[name] for name in joint_names]
                scales[idx] = float(item['scale'])

            pose_chunks.append(np.concatenate((trans, euler_sxyz_to_rot6d_batch(eulers), joints), axis = -1))
            obj_idx_chunks.append(np.full((num_records,), obj_id, dtype = np.int32))
            scale_chunks.append(scales)

    all_poses = np.concatenate(pose_chunks, axis = 0)
    all_obj_idx = np.concatenate(obj_idx_chunks, axis = 0)
    all_scales = np.concatenate(scale_chunks, axis = 0)
    num_objects = len(obj_codes)

    perm = np.random.default_rng(seed).permutation(num_objects)
    num_test = int(round(num_objects * test_ratio))
    test_obj_ids = set(perm[:num_test].tolist())
    test_mesh_save_ids = set(perm[:min(num_test, num_test_meshes)].tolist())

    test_mesh_dir = out_dir / 'test_meshes'
    test_mesh_dir.mkdir(parents = True, exist_ok = True)

    obj_points = np.zeros((num_objects, num_points, 3), dtype = np.float16)
    obj_normals = np.zeros((num_objects, num_points, 3), dtype = np.float16)
    obj_has_mesh = np.zeros((num_objects,), dtype = bool)

    with tarfile.open(meshes_tar, 'r:gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('/coacd/decomposed.obj'):
                continue
            parts = member.name.split('/')
            code = parts[-3] if len(parts) >= 3 else None
            if code not in obj_code_to_idx:
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue

            obj_id = obj_code_to_idx[code]
            raw_obj = handle.read()
            if obj_id in test_mesh_save_ids:
                (test_mesh_dir / f'{code}.obj').write_bytes(raw_obj)

            sampled = parse_obj_and_sample_points(raw_obj, num_points = num_points, rng = np.random.default_rng(seed + obj_id))
            if sampled is None:
                continue

            points, normals = sampled
            obj_points[obj_id] = points.astype(np.float16)
            obj_normals[obj_id] = normals.astype(np.float16)
            obj_has_mesh[obj_id] = True

    valid = obj_has_mesh[all_obj_idx]
    all_poses, all_obj_idx, all_scales = all_poses[valid], all_obj_idx[valid], all_scales[valid]
    is_test_obj = np.array([(oid in test_obj_ids) and obj_has_mesh[oid] for oid in range(num_objects)], dtype = bool)
    is_train_obj = (~is_test_obj) & obj_has_mesh
    is_test_grasp = is_test_obj[all_obj_idx]
    is_train_grasp = is_train_obj[all_obj_idx]

    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    hand_fk = hand_fk.to(device)
    obj_points_tensor = torch.from_numpy(obj_points).float()
    assoc_pt_idx = np.empty((len(all_poses),), dtype = np.int16)

    with torch.no_grad():
        for start in range(0, len(all_poses), 4096):
            end = min(start + 4096, len(all_poses))
            batch_poses = torch.from_numpy(all_poses[start:end]).to(device)
            batch_scales = torch.from_numpy(all_scales[start:end]).to(device)
            batch_points = einx.multiply('b n c, b -> b n c', obj_points_tensor[all_obj_idx[start:end]].to(device), batch_scales)
            palm, thumb, middle = hand_fk.get_heading_keypoints(batch_poses)
            assoc_pt_idx[start:end] = associate_pose_with_object_point(palm, thumb, middle, batch_points).cpu().numpy().astype(np.int16)

    train_poses = all_poses[is_train_grasp]
    payload = {
        'obj_codes': obj_codes,
        'obj_points': torch.from_numpy(obj_points),
        'obj_normals': torch.from_numpy(obj_normals),
        'is_train_obj': torch.from_numpy(is_train_obj),
        'is_test_obj': torch.from_numpy(is_test_obj),
        'poses': torch.from_numpy(all_poses),
        'obj_idx': torch.from_numpy(all_obj_idx),
        'scales': torch.from_numpy(all_scales),
        'assoc_pt_idx': torch.from_numpy(assoc_pt_idx),
        'is_train_grasp': torch.from_numpy(is_train_grasp),
        'is_test_grasp': torch.from_numpy(is_test_grasp),
        'pose_mean': torch.from_numpy(train_poses.mean(axis = 0).astype(np.float32)),
        'pose_std': torch.from_numpy(np.clip(train_poses.std(axis = 0), 1e-4, None).astype(np.float32)),
        'joint_names': list(joint_names),
    }

    torch.save(payload, cache_path)
    print(f'Saved {cache_path} ({cache_path.stat().st_size / 1024**2:.1f} MB) in {time.perf_counter() - start_time:.1f}s', flush = True)

    if not keep_archives:
        for archive_path in (grasps_tar, meshes_tar):
            if archive_path.exists():
                archive_path.unlink()

    return cache_path, mjcf_path

if __name__ == '__main__':
    fire.Fire(prepare_dexgraspnet)
