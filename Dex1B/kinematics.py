from __future__ import annotations
import itertools
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, cat, stack
from torch.nn import Module
from torch.optim import Adam

import einx
from einops import einsum, rearrange, repeat
from torch_einops_utils import orthogonal_component, pack_with_inverse, device_dtype
from torch_einops_utils.shape import shape, size, is_shape

from Dex1B.Dex1B import HandGeometry, exists, default, l2norm

# SO(3) rotation utilities

def _as_mat3(entries: Sequence[Tensor]) -> Tensor:
    return rearrange(stack(entries, dim = -1), '... (i j) -> ... i j', i = 3, j = 3)

def ortho6d_to_matrix(rot6d: Tensor) -> Tensor:
    """6D continuous rotation (..., 6) -> SO(3) matrix (..., 3, 3) via Gram-Schmidt"""

    col_a, col_b = rearrange(rot6d, '... (two c) -> two ... c', two = 2)
    basis_x = l2norm(col_a)
    basis_y = l2norm(orthogonal_component(col_b, basis_x))
    basis_z = torch.linalg.cross(basis_x, basis_y, dim = -1)
    return stack((basis_x, basis_y, basis_z), dim = -1)

def matrix_to_ortho6d(matrix: Tensor) -> Tensor:
    """first two columns of a 3x3 rotation matrix (..., 3, 3) -> (..., 6)"""

    col_x, col_y, _ = matrix.unbind(dim = -1)
    return cat((col_x, col_y), dim = -1)

def euler_xyz_to_matrix(euler: Tensor, intrinsic: bool = False) -> Tensor:
    """XYZ Euler angles (..., 3) -> 3x3 rotation matrices (extrinsic Rz Ry Rx or intrinsic Rx Ry Rz)"""

    rx, ry, rz = euler.unbind(dim = -1)
    cx, sx = rx.cos(), rx.sin()
    cy, sy = ry.cos(), ry.sin()
    cz, sz = rz.cos(), rz.sin()

    if not intrinsic:
        return _as_mat3((
            cz * cy,  cz * sy * sx - sz * cx,  cz * sy * cx + sz * sx,
            sz * cy,  sz * sy * sx + cz * cx,  sz * sy * cx - cz * sx,
            -sy,      cy * sx,                 cy * cx,
        ))

    return _as_mat3((
        cy * cz,                   -cy * sz,                   sy,
        cx * sz + sx * sy * cz,    cx * cz - sx * sy * sz,    -sx * cy,
        sx * sz - cx * sy * cz,    sx * cz + cx * sy * sz,     cx * cy,
    ))

def matrix_to_euler_xyz(matrix: Tensor, intrinsic: bool = False) -> Tensor:
    """3x3 rotation matrices (..., 3, 3) -> XYZ Euler angles (..., 3)"""

    eps = 1e-6
    row0, row1, row2 = matrix.unbind(dim = -2)
    m00, m01, m02 = row0.unbind(dim = -1)
    m10, _, m12 = row1.unbind(dim = -1)
    m20, m21, m22 = row2.unbind(dim = -1)

    if not intrinsic:
        ry = (-m20).clamp(-1. + eps, 1. - eps).asin()
        rx = torch.atan2(m21, m22)
        rz = torch.atan2(m10, m00)
        return stack((rx, ry, rz), dim = -1)

    ry = m02.clamp(-1. + eps, 1. - eps).asin()
    rx = torch.atan2(-m12, m22)
    rz = torch.atan2(-m01, m00)
    return stack((rx, ry, rz), dim = -1)

def quat_wxyz_to_matrix(quat: Tensor) -> Tensor:
    """unit quaternion (w, x, y, z) -> 3x3 rotation matrix"""

    w, x, y, z = l2norm(quat).unbind(dim = -1)

    return _as_mat3((
        1. - 2. * (y * y + z * z),  2. * (x * y - w * z),       2. * (x * z + w * y),
        2. * (x * y + w * z),       1. - 2. * (x * x + z * z),  2. * (y * z - w * x),
        2. * (x * z - w * y),       2. * (y * z + w * x),       1. - 2. * (x * x + y * y),
    ))

def axis_angle_to_matrix(axis: Tensor, angle: Tensor) -> Tensor:
    """Rodrigues rotation formula: unit axis (..., 3) and angle (...) -> (..., 3, 3)"""

    ax, ay, az = l2norm(axis).unbind(dim = -1)
    cos_a, sin_a = angle.cos(), angle.sin()
    one_minus_cos = 1. - cos_a

    return _as_mat3((
        cos_a + ax * ax * one_minus_cos,       ax * ay * one_minus_cos - az * sin_a,  ax * az * one_minus_cos + ay * sin_a,
        ay * ax * one_minus_cos + az * sin_a,  cos_a + ay * ay * one_minus_cos,       ay * az * one_minus_cos - ax * sin_a,
        az * ax * one_minus_cos - ay * sin_a,  az * ay * one_minus_cos + ax * sin_a,  cos_a + az * az * one_minus_cos,
    ))

def rotation_angle_distance(rot_a: Tensor, rot_b: Tensor) -> Tensor:
    """chordal rotation distance 1 - cos(theta) = (3 - tr(R_a^T R_b)) / 2"""

    return (3. - einsum(rot_a, rot_b, '... i j, ... i j -> ...')) * 0.5

def optimize_continuous_euler(
    target_rotations: Tensor,   # (..., t, 3, 3) | (..., t, 6)
    intrinsic: bool = True,
    steps: int = 200,
    lr: float = 0.05,
    smooth_weight: float = 0.1
) -> Tensor:
    """continuous Euler angles optimization over a rotation trajectory (appendix C.2)"""

    target_mats = ortho6d_to_matrix(target_rotations) if is_shape(target_rotations, '... 6') else target_rotations
    target_mats, unpack_batch = pack_with_inverse(target_mats, '* t i j')

    init_euler = matrix_to_euler_xyz(target_mats, intrinsic = intrinsic).detach()
    num_frames = size(init_euler, 'b [t] 3')

    if num_frames > 1:
        first_frame = init_euler[:, :1]
        wrapped_diff = (init_euler.diff(dim = 1) + math.pi) % (2. * math.pi) - math.pi
        init_euler = cat((first_frame, first_frame + wrapped_diff.cumsum(dim = 1)), dim = 1)

    euler = init_euler.clone().requires_grad_()
    optimizer = Adam([euler], lr = lr)

    for _ in range(steps):
        rot_loss = rotation_angle_distance(euler_xyz_to_matrix(euler, intrinsic = intrinsic), target_mats).mean()
        smooth_loss = euler.diff(dim = 1).square().mean() if num_frames > 1 else rot_loss.new_tensor(0.)

        optimizer.zero_grad()
        (rot_loss + smooth_weight * smooth_loss).backward()
        optimizer.step()

    return unpack_batch(euler.detach(), '* t c')

# sphere approximations for primitive collision geometries

def capsule_spheres(
    radius: float,
    half_length: float,
    pos: tuple[float, float, float] = (0., 0., 0.),
    num_spheres: int = 5
) -> list[tuple[float, float, float, float]]:
    """evenly spaced spheres along a Z-aligned capsule"""

    px, py, pz = pos
    if num_spheres <= 1:
        return [(px, py, pz, radius)]

    return [(px, py, float(z), radius) for z in np.linspace(pz - half_length, pz + half_length, num_spheres)]

def box_spheres(
    half_extents: tuple[float, float, float],
    pos: tuple[float, float, float],
    max_per_axis: int = 4
) -> list[tuple[float, float, float, float]]:
    """inscribed sphere grid of radius min(half_extents) inside an axis-aligned box"""

    radius = min(half_extents)

    def axis_coords(center: float, half: float) -> np.ndarray:
        span = max(half - radius, 0.)
        if span <= 1e-6:
            return np.array([center])
        count = min(max_per_axis, max(2, int(math.ceil(half / max(radius, 1e-5)))))
        return np.linspace(center - span, center + span, count)

    grids = (axis_coords(center, half) for center, half in zip(pos, half_extents))
    return [(float(x), float(y), float(z), radius) for x, y, z in itertools.product(*grids)]

# differentiable kinematic tree + runtime MJCF parser

@dataclass
class LinkSpec:
    name: str
    parent: str | None
    pos: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] = (1., 0., 0., 0.)
    joint_name: str | None = None
    joint_axis: tuple[float, float, float] | None = None
    joint_range: tuple[float, float] = (0., 0.)
    spheres: Sequence[tuple[float, float, float, float]] = ()   # (x, y, z, radius)
    contacts: Sequence[tuple[float, float, float]] = ()         # (x, y, z)
    sites: dict[str, tuple[float, float, float]] | None = None

def _parse_floats(attr: str | None, fallback: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(float(val) for val in attr.split()) if attr else fallback

def _find_mjcf_body(mjcf_path: str | Path, root_body: str | None) -> ET.Element:
    xml_root = ET.parse(str(mjcf_path)).getroot()

    if exists(root_body):
        body = xml_root.find(f'.//body[@name="{root_body}"]')
        assert exists(body), f'Body "{root_body}" not found in {mjcf_path}'
        return body

    worldbody = xml_root.find('worldbody')
    body = worldbody.find('body') if exists(worldbody) else xml_root.find('body')
    assert exists(body), f'No <body> found in {mjcf_path}'
    return body

def _is_visual_geom(geom_el: ET.Element) -> bool:
    geom_type = geom_el.attrib.get('type', 'sphere')
    geom_class = geom_el.attrib.get('class', '').lower()
    return geom_type == 'mesh' or 'vizual' in geom_class or 'visual' in geom_class or not exists(geom_el.attrib.get('size'))

def _body_quat_wxyz_from_xml(body_el: ET.Element) -> tuple[float, float, float, float]:
    """parse MJCF body orientation (`quat`, `axisangle`, or intrinsic `euler`) into unit (w, x, y, z)"""

    if 'quat' in body_el.attrib:
        quat = _parse_floats(body_el.attrib['quat'], (1., 0., 0., 0.))
        norm = math.hypot(*quat) or 1.
        return tuple(component / norm for component in quat)

    if 'axisangle' in body_el.attrib:
        ax, ay, az, angle = _parse_floats(body_el.attrib['axisangle'], (0., 0., 1., 0.))
        sin_scale = math.sin(0.5 * angle) / (math.hypot(ax, ay, az) or 1.)
        return (math.cos(0.5 * angle), ax * sin_scale, ay * sin_scale, az * sin_scale)

    if 'euler' in body_el.attrib:
        rx, ry, rz = _parse_floats(body_el.attrib['euler'], (0., 0., 0.))
        cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
        cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
        cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
        return (
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        )

    return (1., 0., 0., 0.)

class KinematicChainFK(Module):
    """hand-agnostic batched differentiable forward kinematics (from LinkSpecs or any MJCF)"""

    def __init__(
        self,
        links: Sequence[LinkSpec],
        rot_type: str = '6d',                   # '6d' | 'euler' | 'euler_intrinsic'
        palm_link_name: str | None = None,
        palm_center_local: tuple[float, float, float] = (0., 0., 0.),
        thumb_tip_site: str | None = None,
        middle_tip_site: str | None = None
    ):
        super().__init__()
        assert rot_type in ('6d', 'euler', 'euler_intrinsic')

        self.rot_type = rot_type
        self.rot_dim = 6 if rot_type == '6d' else 3
        self.links = list(links)
        self.link_name_to_idx = {link.name: idx for idx, link in enumerate(self.links)}
        self.num_links = len(self.links)

        self.parent_indices = [
            self.link_name_to_idx[link.parent] if exists(link.parent) else -1
            for link in self.links
        ]
        assert all(parent < idx for idx, parent in enumerate(self.parent_indices)), 'Parent links must precede children'

        self.joint_names: list[str] = []
        self.link_joint_idx: list[int] = []
        joint_ranges: list[tuple[float, float]] = []

        for link in self.links:
            if not exists(link.joint_name):
                self.link_joint_idx.append(-1)
                continue

            self.link_joint_idx.append(len(self.joint_names))
            self.joint_names.append(link.joint_name)
            joint_ranges.append(link.joint_range)

        self.num_joints = len(self.joint_names)
        self.dim_pose = 3 + self.rot_dim + self.num_joints

        self.register_buffer('link_pos', torch.tensor([link.pos for link in self.links], dtype = torch.float32))
        self.register_buffer('link_rot', quat_wxyz_to_matrix(torch.tensor([link.quat_wxyz for link in self.links], dtype = torch.float32)))
        self.register_buffer('joint_axes', l2norm(torch.tensor([default(link.joint_axis, (0., 0., 1.)) for link in self.links], dtype = torch.float32)))

        joint_ranges_tensor = torch.tensor(joint_ranges, dtype = torch.float32) if joint_ranges else torch.empty(0, 2, dtype = torch.float32)
        joint_lower, joint_upper = joint_ranges_tensor.unbind(dim = -1)
        self.register_buffer('joint_lower', joint_lower)
        self.register_buffer('joint_upper', joint_upper)

        # pack sphere primitives and 2-hop kinematic adjacency mask (avoids false joint self-penetration)

        sphere_rows = [(idx, x, y, z, radius) for idx, link in enumerate(self.links) for x, y, z, radius in link.spheres]
        self.num_spheres = len(sphere_rows)

        sphere_positions = [(x, y, z) for _, x, y, z, _ in sphere_rows]
        sphere_radii = [radius for _, _, _, _, radius in sphere_rows]
        sphere_link_ids = [idx for idx, *_ in sphere_rows]

        sphere_local_pos = torch.tensor(sphere_positions, dtype = torch.float32) if sphere_positions else torch.empty(0, 3, dtype = torch.float32)
        self.register_buffer('sphere_local_pos', sphere_local_pos)
        self.register_buffer('sphere_radii', torch.tensor(sphere_radii, dtype = torch.float32))
        self.register_buffer('sphere_link_ids', torch.tensor(sphere_link_ids, dtype = torch.long))

        adjacency = torch.eye(self.num_links, dtype = torch.bool)
        for idx, parent in enumerate(self.parent_indices):
            if parent >= 0:
                adjacency[idx, parent] = adjacency[parent, idx] = True

        two_hop = einsum(adjacency.float(), adjacency.float(), 'i k, k j -> i j') > 0
        link_ids = self.sphere_link_ids
        exclude_mask = (
            two_hop[rearrange(link_ids, 'm -> m 1'), rearrange(link_ids, 'm -> 1 m')]
            if self.num_spheres > 0 else torch.zeros(0, 0, dtype = torch.bool)
        )
        self.register_buffer('sphere_exclude_mask', exclude_mask)

        # pack contact points

        contact_rows = [(idx, x, y, z) for idx, link in enumerate(self.links) for x, y, z in link.contacts]
        self.num_contacts = len(contact_rows)

        contact_positions = [(x, y, z) for _, x, y, z in contact_rows]
        contact_local_pos = torch.tensor(contact_positions, dtype = torch.float32) if contact_positions else torch.empty(0, 3, dtype = torch.float32)
        self.register_buffer('contact_local_pos', contact_local_pos)
        self.register_buffer('contact_link_ids', torch.tensor([idx for idx, *_ in contact_rows], dtype = torch.long))

        self.site_map: dict[str, tuple[int, tuple[float, float, float]]] = {
            site_name: (idx, site_pos)
            for idx, link in enumerate(self.links)
            if link.sites
            for site_name, site_pos in link.sites.items()
        }

        self.palm_link_idx = self.link_name_to_idx[palm_link_name] if exists(palm_link_name) else 0
        self.register_buffer('palm_center_local', torch.tensor(palm_center_local, dtype = torch.float32))
        self.thumb_tip_site = thumb_tip_site
        self.middle_tip_site = middle_tip_site

    @classmethod
    def from_mjcf(
        cls,
        mjcf_path: str | Path,
        root_body: str | None = None,
        rot_type: str = '6d',
        spheres_per_capsule: int = 5,
        contact_site_prefix: str | None = None,
        distal_contact_offset: dict[str, tuple[float, float, float]] | None = None,
        palm_center_local: tuple[float, float, float] | None = None,
        thumb_tip_site: str | None = None,
        middle_tip_site: str | None = None
    ) -> 'KinematicChainFK':
        start_body = _find_mjcf_body(mjcf_path, root_body)
        links: list[LinkSpec] = []
        root_box_centers: list[tuple[float, float, float]] = []

        def walk(body_el: ET.Element, parent_name: str | None, is_root: bool):
            name = body_el.attrib.get('name', f'link_{len(links)}')
            pos = (0., 0., 0.) if is_root else _parse_floats(body_el.attrib.get('pos'), (0., 0., 0.))
            quat = (1., 0., 0., 0.) if is_root else _body_quat_wxyz_from_xml(body_el)

            joint_name, joint_axis, joint_range = None, None, (0., 0.)
            if not is_root:
                hinge = next((joint for joint in body_el.findall('joint') if joint.attrib.get('type', 'hinge') == 'hinge'), None)
                if exists(hinge):
                    joint_name = hinge.attrib['name']
                    joint_axis = _parse_floats(hinge.attrib.get('axis'), (0., 0., 1.))
                    joint_range = _parse_floats(hinge.attrib.get('range'), (-math.pi, math.pi))

            spheres: list[tuple[float, float, float, float]] = []
            for geom_el in body_el.findall('geom'):
                if _is_visual_geom(geom_el):
                    continue

                geom_type = geom_el.attrib.get('type', 'sphere')
                geom_size = _parse_floats(geom_el.attrib.get('size'), (0.01,))
                geom_pos = _parse_floats(geom_el.attrib.get('pos'), (0., 0., 0.))

                if geom_type == 'capsule' and len(geom_size) >= 2:
                    radius, half_length, *_ = geom_size
                    spheres.extend(capsule_spheres(radius, half_length, geom_pos, num_spheres = spheres_per_capsule))
                elif geom_type == 'box' and len(geom_size) >= 3 and max(geom_size[:3]) >= 0.005:
                    spheres.extend(box_spheres(geom_size[:3], geom_pos))
                    if is_root:
                        root_box_centers.append(geom_pos)
                elif geom_type == 'sphere':
                    radius, *_ = geom_size
                    spheres.append((*geom_pos, radius))

            sites = {
                site_el.attrib['name']: _parse_floats(site_el.attrib.get('pos'), (0., 0., 0.))
                for site_el in body_el.findall('site') if 'name' in site_el.attrib
            }
            contacts = [
                site_pos for site_name, site_pos in sites.items()
                if exists(contact_site_prefix) and site_name.startswith(contact_site_prefix)
            ]

            if exists(distal_contact_offset) and name in distal_contact_offset:
                contacts.append(distal_contact_offset[name])

            child_bodies = body_el.findall('body')
            if not contacts and not child_bodies and not exists(contact_site_prefix) and not exists(distal_contact_offset):
                if sites:
                    contacts.append(next(iter(sites.values())))
                elif spheres:
                    *_, (*sphere_xyz, _) = spheres
                    contacts.append(tuple(sphere_xyz))

            links.append(LinkSpec(
                name = name, parent = parent_name, pos = pos, quat_wxyz = quat,
                joint_name = joint_name, joint_axis = joint_axis, joint_range = joint_range,
                spheres = spheres, contacts = contacts, sites = sites
            ))

            for child in child_bodies:
                walk(child, name, is_root = False)

        walk(start_body, parent_name = None, is_root = True)

        root_link, *_ = links
        default_palm, *_ = root_box_centers or [(0., 0., 0.)]
        palm_center_local = default(palm_center_local, default_palm)

        all_sites = [site for link in links if link.sites for site in link.sites]
        thumb_tip_site = default(thumb_tip_site, next((site for site in all_sites if 'thtip' in site.lower() and 'tch' not in site.lower()), None))
        middle_tip_site = default(middle_tip_site, next((site for site in all_sites if 'mftip' in site.lower() and 'tch' not in site.lower()), None))

        return cls(
            links = links,
            rot_type = rot_type,
            palm_link_name = root_link.name,
            palm_center_local = palm_center_local,
            thumb_tip_site = thumb_tip_site,
            middle_tip_site = middle_tip_site
        )

    @property
    def joint_limits(self) -> tuple[Tensor, Tensor]:
        return (self.joint_lower, self.joint_upper)

    def pose_to_joints(self, pose: Tensor) -> Tensor:
        _, _, joints = pose.split((3, self.rot_dim, self.num_joints), dim = -1)
        return joints

    def parse_pose(self, pose: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        translation, rot_raw, joints = pose.split((3, self.rot_dim, self.num_joints), dim = -1)
        rotation = (
            ortho6d_to_matrix(rot_raw)
            if self.rot_type == '6d'
            else euler_xyz_to_matrix(rot_raw, intrinsic = (self.rot_type == 'euler_intrinsic'))
        )
        return translation, rotation, joints

    def forward_kinematics(self, pose: Tensor) -> tuple[Tensor, Tensor]:
        """world-frame link positions (b, L, 3) and rotations (b, L, 3, 3)"""

        translation, root_rot, joints = self.parse_pose(pose)
        positions, rotations = [], []

        for idx, (parent, joint_idx) in enumerate(zip(self.parent_indices, self.link_joint_idx)):
            if parent == -1:
                pos, rot = translation, root_rot
            else:
                parent_pos, parent_rot = positions[parent], rotations[parent]
                pos = parent_pos + einsum(parent_rot, self.link_pos[idx], 'b r c, c -> b r')
                rot = einsum(parent_rot, self.link_rot[idx], 'b r k, k c -> b r c')

            if joint_idx >= 0:
                joint_rot = axis_angle_to_matrix(self.joint_axes[idx], joints[:, joint_idx])
                rot = einsum(rot, joint_rot, 'b r k, b k c -> b r c')

            positions.append(pos)
            rotations.append(rot)

        return stack(positions, dim = 1), stack(rotations, dim = 1)

    def transform_local_points(
        self,
        link_positions: Tensor,     # (b L 3)
        link_rotations: Tensor,     # (b L 3 3)
        local_points: Tensor,       # (m 3)
        link_ids: Tensor            # (m,)
    ) -> Tensor:
        return link_positions[:, link_ids] + einsum(link_rotations[:, link_ids], local_points, 'b m r c, m c -> b m r')

    def get_site_position(self, pose: Tensor, site_name: str) -> Tensor:
        link_idx, local_pos = self.site_map[site_name]
        link_pos, link_rot = self.forward_kinematics(pose)
        offset = torch.tensor(local_pos, **device_dtype(pose))
        return link_pos[:, link_idx] + einsum(link_rot[:, link_idx], offset, 'b r c, c -> b r')

    def get_heading_keypoints(self, pose: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(palm_center, thumb_tip, middle_finger_tip) each (b, 3) for section III heading"""

        link_pos, link_rot = self.forward_kinematics(pose)
        target_dtype = device_dtype(pose)

        palm_center = link_pos[:, self.palm_link_idx] + einsum(link_rot[:, self.palm_link_idx], self.palm_center_local, 'b r c, c -> b r')

        def site_or_contact(site_name: str | None, fallback_idx: int) -> Tensor:
            if exists(site_name) and site_name in self.site_map:
                idx, loc = self.site_map[site_name]
                return link_pos[:, idx] + einsum(link_rot[:, idx], torch.tensor(loc, **target_dtype), 'b r c, c -> b r')
            contacts = self.transform_local_points(link_pos, link_rot, self.contact_local_pos, self.contact_link_ids)
            return contacts[:, fallback_idx]

        return palm_center, site_or_contact(self.thumb_tip_site, -1), site_or_contact(self.middle_tip_site, self.num_contacts // 2)

    def forward(self, pose: Tensor) -> HandGeometry:
        link_pos, link_rot = self.forward_kinematics(pose)

        sphere_centers = self.transform_local_points(link_pos, link_rot, self.sphere_local_pos, self.sphere_link_ids)
        contact_points = (
            self.transform_local_points(link_pos, link_rot, self.contact_local_pos, self.contact_link_ids)
            if self.num_contacts > 0 else None
        )

        return HandGeometry(
            sphere_centers = sphere_centers,
            sphere_radii = self.sphere_radii,
            contact_points = contact_points,
            sphere_link_ids = self.sphere_link_ids
        )

# pure-PyTorch signed mesh SDF for convex-decomposed OBJ meshes (no CUDA/Warp)

def load_obj_submeshes(obj_path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """parse Wavefront OBJ into per-group convex submeshes"""

    all_verts, groups, current_faces = [], [], []

    with open(str(obj_path), 'r') as handle:
        for line in handle:
            if line.startswith('v '):
                _, vx, vy, vz, *_ = line.split()
                all_verts.append((float(vx), float(vy), float(vz)))
            elif line.startswith(('o ', 'g ')) and current_faces:
                groups.append(current_faces)
                current_faces = []
            elif line.startswith('f '):
                first, *rest = (int(token.split('/')[0]) - 1 for token in line.split()[1:])
                current_faces.extend((first, a, b) for a, b in zip(rest[:-1], rest[1:]))

    if current_faces:
        groups.append(current_faces)

    verts_arr = np.asarray(all_verts, dtype = np.float32)
    submeshes = []

    for group_faces in groups:
        if len(group_faces) < 4:
            continue
        flat_faces = rearrange(np.asarray(group_faces, dtype = np.int32), 'f three -> (f three)')
        unique_verts, remapped = np.unique(flat_faces, return_inverse = True)
        if len(unique_verts) >= 4:
            submeshes.append((verts_arr[unique_verts], rearrange(remapped, '(f three) -> f three', three = 3)))

    if submeshes or len(verts_arr) < 4:
        return submeshes

    all_faces = [tri for group in groups for tri in group]
    return [(verts_arr, np.asarray(all_faces, dtype = np.int32))] if len(all_faces) >= 4 else []

class ConvexDecompositionMeshSDF(Module):
    """
    Pure-PyTorch half-space signed distance field for convex-decomposed meshes (CoACD OBJs).
    For each convex part C_l = {x : n_f . x + b_f <= 0}:
      SDF_l(x) = max_f (n_f . x + b_f),   SDF(x) = min_l SDF_l(x).
    """

    def __init__(
        self,
        submeshes: Sequence[tuple[np.ndarray, np.ndarray]],
        scale: float = 1.,
        dedup_decimals: int | None = 2
    ):
        super().__init__()
        self.default_scale = float(scale)

        normal_chunks, offset_chunks, part_id_chunks = [], [], []
        num_parts = 0

        for verts, faces in submeshes:
            vertices = np.asarray(verts, dtype = np.float32)
            idx0, idx1, idx2 = rearrange(np.asarray(faces, dtype = np.int64), 'f three -> three f')
            v0, v1, v2 = vertices[idx0], vertices[idx1], vertices[idx2]

            normals = np.cross(v1 - v0, v2 - v0)
            lengths = np.linalg.norm(normals, axis = 1)
            valid = lengths > 1e-12
            if not valid.any():
                continue

            v0, v1, v2 = v0[valid], v1[valid], v2[valid]
            normals = einx.divide('f c, f -> f c', normals[valid], lengths[valid])

            tri_centers = (v0 + v1 + v2) / 3.
            inward = np.einsum('f c, f c -> f', tri_centers - vertices.mean(axis = 0), normals) < 0
            normals = einx.where('f, f c, f c', inward, -normals, normals)
            offsets = -np.einsum('f c, f c -> f', normals, v0)

            if exists(dedup_decimals):
                keys = np.round(np.concatenate((normals, rearrange(offsets, 'f -> f 1') * 100.), axis = 1), dedup_decimals)
                _, unique_idx = np.unique(keys, axis = 0, return_index = True)
                normals, offsets = normals[unique_idx], offsets[unique_idx]

            normal_chunks.append(torch.from_numpy(normals.astype(np.float32)))
            offset_chunks.append(torch.from_numpy(offsets.astype(np.float32)))
            part_id_chunks.append(torch.full((len(normals),), num_parts, dtype = torch.long))
            num_parts += 1

        assert num_parts > 0, 'Mesh contains no valid non-degenerate faces'
        self.num_parts = num_parts
        self.register_buffer('normals', cat(normal_chunks, dim = 0))
        self.register_buffer('unit_offsets', cat(offset_chunks, dim = 0))
        self.register_buffer('part_ids', cat(part_id_chunks, dim = 0))

    @classmethod
    def from_obj(
        cls,
        obj_path: str | Path,
        scale: float = 1.,
        dedup_decimals: int | None = 2
    ) -> 'ConvexDecompositionMeshSDF':
        return cls(load_obj_submeshes(obj_path), scale = scale, dedup_decimals = dedup_decimals)

    def signed_distance(
        self,
        points: Tensor,                         # (b m 3)
        scales: Tensor | float | None = None    # (b,) | float | None
    ) -> Tensor:
        batch, num_spheres = shape(points, '[b m] 3')
        target_dtype = device_dtype(points)

        scale_tensor = (
            scales.to(**target_dtype)
            if isinstance(scales, Tensor)
            else torch.full((batch,), float(default(scales, self.default_scale)), **target_dtype)
        )

        half_spaces = (
            einsum(points, self.normals, 'b m c, p c -> b m p') +
            einx.multiply('b, p -> b 1 p', scale_tensor, self.unit_offsets)
        )

        if self.num_parts == 1:
            return half_spaces.amax(dim = -1)

        flat_hs = rearrange(half_spaces, 'b m p -> (b m) p')
        part_hs = flat_hs.new_full(shape(flat_hs, 'bm p').replace(p = self.num_parts), -1e9)
        part_ids = repeat(self.part_ids, 'p -> bm p', bm = batch * num_spheres)
        part_hs.scatter_reduce_(1, part_ids, flat_hs, reduce = 'amax', include_self = False)

        return rearrange(part_hs.amin(dim = -1), '(b m) -> b m', b = batch, m = num_spheres)

    def penetration(
        self,
        hand_points: Tensor,
        hand_radii: Tensor,
        scales: Tensor | float | None = None
    ) -> Tensor:
        return (hand_radii - self.signed_distance(hand_points, scales = scales)).relu()

    def sdf_loss(
        self,
        hand_points: Tensor,
        hand_radii: Tensor,
        scales: Tensor | float | None = None,
        squared: bool = False,
        reduce: bool = True
    ) -> Tensor:
        pen = self.penetration(hand_points, hand_radii, scales = scales)
        per_sample = einsum(pen, pen, 'b m, b m -> b') if squared else pen.sum(dim = -1)
        return per_sample.mean() if reduce else per_sample

    forward = sdf_loss

MeshSDF = ConvexDecompositionMeshSDF
