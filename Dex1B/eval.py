from __future__ import annotations
import copy
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, cdist
import einx
from einops import rearrange, reduce
from torch_einops_utils import device_dtype
from torch_einops_utils.shape import size, is_shape

from Dex1B.Dex1B import HandGeometry, exists, default, masked_cdist
from Dex1B.kinematics import (
    KinematicChainFK,
    load_obj_submeshes,
    _find_mjcf_body,
    _is_visual_geom,
)

# helpers

def _to_numpy(value: Tensor | np.ndarray, dtype = np.float64) -> np.ndarray:
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy().astype(dtype)
    return np.asarray(value, dtype = dtype)

# geometry & diversity metrics (appendix A)

@torch.no_grad()
def compute_penetration(
    surface_points: Tensor,     # (b n 3)
    hand_geometry: HandGeometry,
    mask: Tensor | None = None
) -> Tensor:
    """maximal sphere-pointcloud penetration depth (meters) per grasp"""

    closest = masked_cdist(hand_geometry.sphere_centers, surface_points, mask = mask).amin(dim = -1)
    return (hand_geometry.sphere_radii - closest).relu().amax(dim = -1)

@torch.no_grad()
def compute_contact_ratio(
    surface_points: Tensor,     # (b n 3)
    contact_points: Tensor,     # (b k 3)
    thres_contact: float = 0.01,
    min_contacts: int = 2
) -> tuple[Tensor, Tensor]:
    min_dist = cdist(contact_points, surface_points).amin(dim = -1)
    num_in_contact = reduce((min_dist < thres_contact).long(), 'b k -> b', 'sum')
    return num_in_contact, num_in_contact >= min_contacts

def _orthonormal_tangent_frame(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_normals = len(normals)
    reference = np.zeros((num_normals, 3), dtype = np.float64)
    reference[np.arange(num_normals), np.argmin(np.abs(normals), axis = 1)] = 1.

    tangent_u = np.cross(normals, reference)
    tangent_u /= np.linalg.norm(tangent_u, axis = 1, keepdims = True).clip(min = 1e-12)
    tangent_v = np.cross(normals, tangent_u)
    return tangent_u, tangent_v

def _ferrari_canny_q1(
    contact_points: np.ndarray,     # (k 3)
    inward_normals: np.ndarray,     # (k 3)
    mu: float = 0.5,
    cone_sides: int = 8,
    torque_scale: float = 10.
) -> float:
    """Ferrari-Canny Q1: radius of largest 6D ball inside friction-cone wrench hull"""

    from scipy.spatial import ConvexHull, QhullError

    if contact_points.ndim != 2 or len(contact_points) < 2:
        return 0.

    points = np.asarray(contact_points, dtype = np.float64)
    normals = np.asarray(inward_normals, dtype = np.float64)
    lengths = np.linalg.norm(normals, axis = 1)
    valid = lengths > 1e-8

    if valid.sum() < 2:
        return 0.

    points = points[valid]
    normals = einx.divide('k c, k -> k c', normals[valid], lengths[valid])
    tangent_u, tangent_v = _orthonormal_tangent_frame(normals)

    angles = np.linspace(0., 2. * np.pi, cone_sides, endpoint = False)
    tangents = np.einsum('s, k c -> s k c', np.cos(angles), tangent_u) + np.einsum('s, k c -> s k c', np.sin(angles), tangent_v)

    forces = einx.add('k c, s k c -> s k c', normals, mu * tangents)
    torques = torque_scale * np.cross(rearrange(points, 'k c -> 1 k c'), forces)
    wrenches = rearrange(np.concatenate((forces, torques), axis = -1), 's k d -> (s k) d')

    if len(wrenches) < 7:
        return 0.

    try:
        hull = ConvexHull(wrenches)
    except QhullError:
        return 0.

    # origin lies inside wrench hull iff all facet offsets b < 0 in a . x + b <= 0

    normals_6d, offsets_col = np.split(hull.equations, (6,), axis = -1)
    offsets = rearrange(offsets_col, 'f 1 -> f')

    if np.any(offsets >= 0.):
        return 0.

    facet_norms = np.sqrt(np.einsum('f d, f d -> f', normals_6d, normals_6d)).clip(min = 1e-12)
    return float(np.min(-offsets / facet_norms))

@torch.no_grad()
def compute_q1_score(
    hand_geometry: HandGeometry,
    surface_points: Tensor,         # (b n 3)
    surface_normals: Tensor,        # (b n 3)
    thres_contact: float = 0.01,
    mu: float = 0.5,
    cone_sides: int = 8,
    torque_scale: float = 10.,
    max_contacts: int = 16,
    use_spheres: bool = True
) -> Tensor:
    """Ferrari-Canny Q1 score (appendix A) for a batch of grasps"""

    if use_spheres:
        min_dist, nearest_idx = cdist(hand_geometry.sphere_centers, surface_points).min(dim = -1)
        surface_dist = (min_dist - hand_geometry.sphere_radii).abs()
    else:
        assert exists(hand_geometry.contact_points)
        surface_dist, nearest_idx = cdist(hand_geometry.contact_points, surface_points).min(dim = -1)

    points_np = _to_numpy(surface_points, np.float32)
    normals_np = _to_numpy(surface_normals, np.float32)
    dists_np = _to_numpy(surface_dist, np.float32)
    indices_np = _to_numpy(nearest_idx, np.int64)

    scores = np.zeros(size(surface_points, '[b] n 3'), dtype = np.float32)

    for idx, (pts, nrms, dists, nearest) in enumerate(zip(points_np, normals_np, dists_np, indices_np)):
        in_contact = dists < thres_contact
        if in_contact.sum() < 2:
            continue

        contact_indices = np.unique(nearest[in_contact])
        if len(contact_indices) > max_contacts:
            contact_indices = contact_indices[np.linspace(0, len(contact_indices) - 1, max_contacts, dtype = int)]

        scores[idx] = _ferrari_canny_q1(
            pts[contact_indices], -nrms[contact_indices],
            mu = mu, cone_sides = cone_sides, torque_scale = torque_scale
        )

    return torch.tensor(scores, dtype = torch.float32, device = surface_points.device)

def compute_joint_entropy(
    joints: Tensor | np.ndarray,            # (N d)
    joint_limits: tuple[Tensor, Tensor],    # ((d,), (d,))
    num_bins: int = 10000
) -> tuple[float, float, np.ndarray]:
    """Shannon entropy (nats) of per-joint histograms across 10,000 bins (appendix A)"""

    joints_np = _to_numpy(joints)
    lower, upper = (_to_numpy(bound) for bound in joint_limits)

    _, num_joints = joints_np.shape
    entropies = np.zeros(num_joints, dtype = np.float64)

    for idx, (values, lo, hi) in enumerate(zip(rearrange(joints_np, 'n d -> d n'), lower, upper)):
        hist, _ = np.histogram(np.clip(values, lo, hi), bins = num_bins, range = (float(lo), float(hi)))
        total = hist.sum()
        if total == 0:
            continue

        probs = hist[hist > 0] / total
        entropies[idx] = float(-np.einsum('i, i ->', probs, np.log(probs)))

    return float(entropies.mean()), float(entropies.std()), entropies

# dynamic MuJoCo 6-gravity-direction physics validator (loads any MJCF at runtime)

_STL_DTYPE = np.dtype([('normal', '<3f4'), ('v0', '<3f4'), ('v1', '<3f4'), ('v2', '<3f4'), ('attr', '<u2')])

def _encode_binary_stl(verts: np.ndarray, faces: np.ndarray, scale: float) -> bytes:
    scaled = (verts * scale).astype(np.float32)
    idx0, idx1, idx2 = rearrange(faces, 'f three -> three f')
    v0, v1, v2 = scaled[idx0], scaled[idx1], scaled[idx2]

    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis = 1, keepdims = True).clip(min = 1e-12)

    records = np.empty(len(faces), dtype = _STL_DTYPE)
    records['normal'], records['v0'], records['v1'], records['v2'], records['attr'] = normals, v0, v1, v2, 0
    return bytes(80) + struct.pack('<I', len(faces)) + records.tobytes()

def _extract_hand_subtree_xml(hand_mjcf_path: str | Path, root_body: str | None) -> tuple[ET.Element, list[str]]:
    subtree = copy.deepcopy(_find_mjcf_body(hand_mjcf_path, root_body))
    subtree.attrib['pos'] = '0 0 0'
    for attr in ('quat', 'euler', 'axisangle', 'childclass'):
        subtree.attrib.pop(attr, None)

    for joint_el in list(subtree.findall('joint')):
        subtree.remove(joint_el)

    joint_names: list[str] = []

    def sanitize(body_el: ET.Element, is_root: bool):
        body_el.attrib.pop('childclass', None)

        for geom_el in list(body_el.findall('geom')):
            if _is_visual_geom(geom_el):
                body_el.remove(geom_el)
                continue

            geom_size = [float(val) for val in geom_el.attrib['size'].split()]
            if geom_el.attrib.get('type', 'sphere') == 'box' and max(geom_size) < 0.005:
                body_el.remove(geom_el)
                continue

            for attr in ('class', 'material', 'rgba', 'group', 'condim'):
                geom_el.attrib.pop(attr, None)

        for site_el in list(body_el.findall('site')):
            body_el.remove(site_el)

        if not is_root:
            for joint_el in body_el.findall('joint'):
                if joint_el.attrib.get('type', 'hinge') == 'hinge':
                    joint_names.append(joint_el.attrib['name'])
                for attr in ('class', 'user', 'damping', 'armature', 'frictionloss'):
                    joint_el.attrib.pop(attr, None)

        for child in body_el.findall('body'):
            sanitize(child, is_root = False)

    sanitize(subtree, is_root = True)
    return subtree, joint_names

@dataclass
class GraspEvalResult:
    success: bool
    num_directions_held: int
    max_penetration_cm: float
    displacements: list[float]

class MuJoCoGraspValidator:
    """hand-agnostic 6-gravity-direction MuJoCo physics validator (appendix A & Table 4)"""

    GRAVITY_DIRS = (
        ( 9.81,  0.,    0.  ),
        (-9.81,  0.,    0.  ),
        ( 0.,    9.81,  0.  ),
        ( 0.,   -9.81,  0.  ),
        ( 0.,    0.,    9.81),
        ( 0.,    0.,   -9.81),
    )

    def __init__(
        self,
        hand_mjcf_path: str | Path,
        hand_fk: KinematicChainFK,
        root_body: str | None = None,
        squeeze_signs: np.ndarray | None = None,
        obj_mass: float = 0.1,
        friction: float = 1.,
        timestep: float = 0.005,
        sim_steps: int = 160,
        squeeze_rad: float = 0.08,
        max_disp: float = 0.08,
        thres_pen_cm: float = 0.5,
        kp: float = 20.,
        kd: float = 1.
    ):
        self.hand_mjcf_path = Path(hand_mjcf_path)
        self.hand_fk = hand_fk
        self.obj_mass = obj_mass
        self.friction = friction
        self.timestep = timestep
        self.sim_steps = sim_steps
        self.squeeze_rad = squeeze_rad
        self.max_disp = max_disp
        self.thres_pen_cm = thres_pen_cm
        self.kp = kp
        self.kd = kd

        first_link, *_ = hand_fk.links
        root_body = default(root_body, first_link.name)
        self._hand_subtree, self.joint_names = _extract_hand_subtree_xml(self.hand_mjcf_path, root_body)
        self._root_body_name = self._hand_subtree.attrib['name']
        assert self.joint_names == hand_fk.joint_names, 'MJCF joint order must match hand_fk.joint_names'

        if exists(squeeze_signs):
            self.squeeze_signs = np.asarray(squeeze_signs, dtype = np.float64)
        else:
            lower, upper = _to_numpy(hand_fk.joint_lower), _to_numpy(hand_fk.joint_upper)
            closes_pos = (lower >= -1e-3) & (upper > 0.5)
            closes_neg = (upper <= 1e-3) & (lower < -0.5)
            self.squeeze_signs = np.where(closes_pos, 1., np.where(closes_neg, -1., 0.))

        self._model_cache: dict[tuple[str, float], tuple] = {}

    def _build_scene(self, obj_path: str, scale: float):
        import mujoco

        submeshes = load_obj_submeshes(obj_path)
        assets: dict[str, bytes] = {}

        root = ET.Element('mujoco', model = 'dex1b_grasp_eval')
        ET.SubElement(root, 'compiler', angle = 'radian')
        ET.SubElement(root, 'option', timestep = str(self.timestep), iterations = '30', integrator = 'implicitfast', gravity = '0 0 -9.81')

        defaults = ET.SubElement(root, 'default')
        ET.SubElement(defaults, 'joint', limited = 'true', armature = '0.005', damping = str(self.kd))
        ET.SubElement(defaults, 'geom', contype = '1', conaffinity = '2', friction = f'{self.friction} 0.01 0.002', solref = '0.01 1', solimp = '0.95 0.99 0.001', margin = '0.0005')
        ET.SubElement(defaults, 'position', kp = str(self.kp), forcelimited = 'true', forcerange = '-3.0 3.0')

        asset_el = ET.SubElement(root, 'asset')
        worldbody = ET.SubElement(root, 'worldbody')

        # object rigid body

        all_verts = np.concatenate([verts for verts, _ in submeshes], axis = 0) * scale
        com_x, com_y, com_z = all_verts.mean(axis = 0)
        ex2, ey2, ez2 = np.ptp(all_verts, axis = 0).clip(min = 0.01) ** 2
        ix, iy, iz = self.obj_mass * (ey2 + ez2) / 12., self.obj_mass * (ex2 + ez2) / 12., self.obj_mass * (ex2 + ey2) / 12.

        obj_body = ET.SubElement(worldbody, 'body', name = 'object', pos = '0 0 0')
        ET.SubElement(obj_body, 'freejoint', name = 'obj_free')
        ET.SubElement(obj_body, 'inertial', pos = f'{com_x:.6f} {com_y:.6f} {com_z:.6f}', mass = str(self.obj_mass), diaginertia = f'{ix:.8f} {iy:.8f} {iz:.8f}')

        for idx, (verts, faces) in enumerate(submeshes):
            filename = f'obj_part_{idx}.stl'
            assets[filename] = _encode_binary_stl(verts, faces, scale)
            ET.SubElement(asset_el, 'mesh', name = f'obj_mesh_{idx}', file = filename)
            ET.SubElement(
                obj_body, 'geom', name = f'obj_geom_{idx}', type = 'mesh', mesh = f'obj_mesh_{idx}',
                contype = '2', conaffinity = '1', friction = f'{self.friction} 0.01 0.002',
                solref = '0.01 1', solimp = '0.95 0.99 0.001'
            )

        # mocap anchor + dynamically injected hand subtree

        mocap_body = ET.SubElement(worldbody, 'body', name = 'palm_mocap', mocap = 'true', pos = '0 0 0')
        ET.SubElement(mocap_body, 'geom', type = 'sphere', size = '0.001', contype = '0', conaffinity = '0')

        hand_body = copy.deepcopy(self._hand_subtree)
        hand_body.insert(0, ET.Element('freejoint', name = 'palm_free'))
        worldbody.append(hand_body)

        equality = ET.SubElement(root, 'equality')
        ET.SubElement(equality, 'weld', body1 = 'palm_mocap', body2 = self._root_body_name, solref = '0.002 1', solimp = '0.99 0.999 0.0001')

        actuators = ET.SubElement(root, 'actuator')
        for idx, joint_name in enumerate(self.joint_names):
            ET.SubElement(actuators, 'position', name = f'act_{idx}', joint = joint_name)

        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding = 'unicode'), assets = assets)
        return model, mujoco.MjData(model)

    def _get_model(self, obj_path: str, scale: float):
        key = (obj_path, round(float(scale), 5))
        if key not in self._model_cache:
            if len(self._model_cache) >= 32:
                self._model_cache.pop(next(iter(self._model_cache)))
            self._model_cache[key] = self._build_scene(obj_path, scale)
        return self._model_cache[key]

    def evaluate_grasp(
        self,
        pose: Tensor | np.ndarray,
        obj_path: str,
        scale: float,
        surface_points: Tensor | None = None
    ) -> GraspEvalResult:
        import mujoco

        pose_tensor = torch.as_tensor(pose, dtype = torch.float32).detach()
        pose_batch = rearrange(pose_tensor, 'd -> 1 d') if is_shape(pose_tensor, 'd') else pose_tensor[:1]

        fk_device = device_dtype(self.hand_fk)['device']
        pose_on_fk = pose_batch.to(fk_device)
        trans_batch, rot_batch, joints_batch = self.hand_fk.parse_pose(pose_on_fk)

        translation = rearrange(_to_numpy(trans_batch), '1 c -> c')
        rotation = rearrange(_to_numpy(rot_batch), '1 i j -> i j')
        joints = rearrange(_to_numpy(joints_batch), '1 d -> d')
        quat = np.zeros(4, dtype = np.float64)
        mujoco.mju_mat2Quat(quat, rearrange(rotation, 'i j -> (i j)'))

        lower, upper = _to_numpy(self.hand_fk.joint_lower), _to_numpy(self.hand_fk.joint_upper)
        joints_clamped = np.clip(joints, lower, upper)
        target_ctrl = np.clip(joints_clamped + self.squeeze_rad * self.squeeze_signs, lower, upper)

        model, data = self._get_model(obj_path, scale)
        obj_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'obj_free')]
        palm_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'palm_free')]
        obj_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'object')
        joint_qadrs = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in self.joint_names])

        def reset_state(gravity = None):
            mujoco.mj_resetData(model, data)
            if exists(gravity):
                model.opt.gravity[:] = gravity
            data.qpos[obj_qadr:obj_qadr + 3] = 0.
            data.qpos[obj_qadr + 3:obj_qadr + 7] = (1., 0., 0., 0.)
            data.qpos[palm_qadr:palm_qadr + 3] = translation
            data.qpos[palm_qadr + 3:palm_qadr + 7] = quat
            data.mocap_pos[0], data.mocap_quat[0] = translation, quat
            data.qpos[joint_qadrs] = joints_clamped
            data.ctrl[:] = target_ctrl
            mujoco.mj_forward(model, data)

        if exists(surface_points):
            points = surface_points.detach().to(fk_device)
            points_batch = rearrange(points, 'n c -> 1 n c') if is_shape(points, 'n 3') else points[:1]
            max_pen_cm = float(compute_penetration(points_batch, self.hand_fk(pose_on_fk)).item() * 100.)
        else:
            reset_state()
            max_pen_cm = max((max(0., -data.contact[idx].dist * 100.) for idx in range(data.ncon)), default = 0.)

        held_count, displacements = 0, []
        for gravity in self.GRAVITY_DIRS:
            reset_state(gravity)
            init_pos = data.xpos[obj_body_id].copy()

            for _ in range(self.sim_steps):
                mujoco.mj_step(model, data)

            disp = float(np.linalg.norm(data.xpos[obj_body_id] - init_pos))
            displacements.append(disp)
            held_count += int(disp < self.max_disp and data.ncon > 0)

        return GraspEvalResult(
            success = held_count >= 1 and max_pen_cm < self.thres_pen_cm,
            num_directions_held = held_count,
            max_penetration_cm = max_pen_cm,
            displacements = displacements
        )
