import tempfile
from pathlib import Path
import pytest

import torch
from torch import nn
from torch.nn import Module
import einx
from einops import rearrange, repeat, einsum
from torch_einops_utils.shape import size

from Dex1B import (
    HandGeometry,
    PointNet,
    PointTransformer,
    CVAE,
    DexSimple,
    LinkSpec,
    KinematicChainFK,
    MeshSDF,
    capsule_spheres,
    box_spheres,
    ortho6d_to_matrix,
    matrix_to_ortho6d,
    euler_xyz_to_matrix,
    matrix_to_euler_xyz,
    optimize_continuous_euler,
    simple_sdf_loss,
    contact_distance_loss,
    smoothness_loss,
    joint_limit_loss,
    self_penetration_loss,
    estimate_contact_normals,
    force_closure_loss,
    task_wrench_space_loss,
    associate_pose_with_object_point,
    debias_sample,
    post_optimize,
    optimize_grasp,
    optimize_articulation,
    plan_reaching_trajectory,
    generate_lifting_trajectory,
    generate_articulation_trajectory,
    IterativeDataEngine,
    compute_penetration,
    compute_contact_ratio,
    compute_q1_score,
    compute_joint_entropy,
)

class MockHandFK(Module):
    def __init__(self, dim_pose, num_spheres = 16, num_contacts = 5):
        super().__init__()
        self.to_spheres = nn.Linear(dim_pose, num_spheres * 3)
        self.to_contacts = nn.Linear(dim_pose, num_contacts * 3)
        self.register_buffer('radii', torch.rand(num_spheres) * 1e-2)
        self.register_buffer('link_ids', torch.randint(0, 4, (num_spheres,)))

    def forward(self, pose):
        batch = size(pose, '[b] d')
        centers = rearrange(self.to_spheres(pose), 'b (m c) -> b m c', c = 3)
        contacts = rearrange(self.to_contacts(pose), 'b (k c) -> b k c', c = 3)
        radii = repeat(self.radii, 'm -> b m', b = batch)
        link_ids = repeat(self.link_ids, 'm -> b m', b = batch)
        return HandGeometry(centers, radii, contacts, link_ids)

def make_synthetic_hand_fk(rot_type = '6d') -> KinematicChainFK:
    """Clean synthetic 3-finger (6-DoF) articulated hand for unit testing."""
    links = [
        LinkSpec(
            name = 'palm', parent = None, pos = (0., 0., 0.),
            spheres = box_spheres((0.03, 0.01, 0.04), (0., 0., 0.03)),
            sites = {'palm_center': (0., -0.01, 0.03)}
        ),
        LinkSpec(
            name = 'f1_prox', parent = 'palm', pos = (0.02, 0., 0.07),
            joint_name = 'f1_j0', joint_axis = (1., 0., 0.), joint_range = (0., 1.5),
            spheres = capsule_spheres(0.008, 0.015, (0., 0., 0.015), 3)
        ),
        LinkSpec(
            name = 'f1_dist', parent = 'f1_prox', pos = (0., 0., 0.03),
            joint_name = 'f1_j1', joint_axis = (1., 0., 0.), joint_range = (0., 1.5),
            spheres = capsule_spheres(0.007, 0.012, (0., 0., 0.012), 3),
            contacts = [(0., -0.007, 0.015)],
            sites = {'f1_tip': (0., 0., 0.024)}
        ),
        LinkSpec(
            name = 'f2_prox', parent = 'palm', pos = (-0.02, 0., 0.07),
            joint_name = 'f2_j0', joint_axis = (1., 0., 0.), joint_range = (0., 1.5),
            spheres = capsule_spheres(0.008, 0.015, (0., 0., 0.015), 3)
        ),
        LinkSpec(
            name = 'f2_dist', parent = 'f2_prox', pos = (0., 0., 0.03),
            joint_name = 'f2_j1', joint_axis = (1., 0., 0.), joint_range = (0., 1.5),
            spheres = capsule_spheres(0.007, 0.012, (0., 0., 0.012), 3),
            contacts = [(0., -0.007, 0.015)],
            sites = {'f2_tip': (0., 0., 0.024)}
        ),
        LinkSpec(
            name = 'th_prox', parent = 'palm', pos = (0.03, -0.01, 0.02),
            quat_wxyz = (0.92388, 0., 0.38268, 0.),
            joint_name = 'th_j0', joint_axis = (0., 1., 0.), joint_range = (-1.0, 1.0),
            spheres = capsule_spheres(0.009, 0.015, (0., 0., 0.015), 3)
        ),
        LinkSpec(
            name = 'th_dist', parent = 'th_prox', pos = (0., 0., 0.03),
            joint_name = 'th_j1', joint_axis = (0., 1., 0.), joint_range = (-1.2, 0.),
            spheres = capsule_spheres(0.008, 0.012, (0., 0., 0.012), 3),
            contacts = [(-0.008, 0., 0.015)],
            sites = {'th_tip': (0., 0., 0.024)}
        ),
    ]
    return KinematicChainFK(
        links, rot_type = rot_type,
        palm_link_name = 'palm', palm_center_local = (0., -0.01, 0.03),
        thumb_tip_site = 'th_tip', middle_tip_site = 'f1_tip'
    )

def test_encoders():
    points = torch.randn(2, 64, 3)
    mask = torch.randint(0, 2, (2, 64)).bool()

    # PointNet with bottleneck self-attention (default) and without
    for attn_depth in (1, 0):
        pointnet = PointNet(dim = 128, num_attn_tokens = 16, attn_depth = attn_depth, attn_heads = 4)
        global_feat, local_feat = pointnet(points, mask = mask)
        assert global_feat.shape == (2, 128)
        assert local_feat.shape == (2, 64, 128)

    point_transformer = PointTransformer(dim = 128)
    global_feat_t, local_feat_t = point_transformer(points, mask = mask)
    assert global_feat_t.shape == (2, 128)
    assert local_feat_t.shape == (2, 64, 128)

def test_losses():
    surface_points = torch.randn(2, 1024, 3).requires_grad_()
    surface_normals = nn.functional.normalize(torch.randn(2, 1024, 3), dim = -1)
    mask = torch.randint(0, 2, (2, 1024)).bool()

    hand_points = torch.randn(2, 16, 3)
    hand_point_radius = torch.rand(2, 16)

    sdf_loss = simple_sdf_loss(surface_points, hand_points, hand_point_radius, mask)
    sdf_loss.backward()
    assert sdf_loss.numel() == 1

    contact_points = torch.randn(2, 5, 3, requires_grad = True)
    c_loss = contact_distance_loss(surface_points.detach(), contact_points, mask = mask)
    assert c_loss.numel() == 1

    c_normals = estimate_contact_normals(contact_points, surface_points.detach(), surface_normals, mask = mask)
    fc_loss = force_closure_loss(contact_points, c_normals)
    fc_loss.backward()
    assert fc_loss.numel() == 1 and contact_points.grad is not None

    tws_rev = task_wrench_space_loss(contact_points.detach(), c_normals, joint_axis = torch.tensor([0., 0., 1.]), joint_type = 'revolute')
    tws_pri = task_wrench_space_loss(contact_points.detach(), c_normals, joint_axis = torch.tensor([1., 0., 0.]), joint_type = 'prismatic')
    assert tws_rev.numel() == 1 and tws_pri.numel() == 1

    poses = torch.randn(2, 4, 25)
    s_loss = smoothness_loss(poses, dt = 0.04)
    assert s_loss.numel() == 1

    joints = torch.randn(2, 25)
    j_limits = (torch.full((25,), -1.), torch.full((25,), 1.))
    j_loss = joint_limit_loss(joints, j_limits)
    assert j_loss.numel() == 1

    sphere_centers = torch.randn(2, 16, 3)
    sphere_radii = torch.rand(16) * 0.05
    sphere_link_ids = torch.randint(0, 4, (16,))
    self_loss = self_penetration_loss(sphere_centers, sphere_radii, sphere_link_ids)
    assert self_loss.numel() == 1

@pytest.mark.parametrize('num_frames', (1, 4))
@pytest.mark.parametrize('condition_on_local_point_feature', (True, False))
@pytest.mark.parametrize('encoder_type', ('transformer', 'pointnet'))
def test_dex_simple(num_frames, condition_on_local_point_feature, encoder_type):
    dim_pose = 25

    if encoder_type == 'pointnet':
        point_encoder = PointNet(dim = 256)
    else:
        point_encoder = PointTransformer(dim = 256)

    model = DexSimple(
        dim_pose = dim_pose,
        num_frames = num_frames,
        point_encoder = point_encoder,
        condition_on_local_point_feature = condition_on_local_point_feature,
        hand_fk = MockHandFK(dim_pose)
    )

    hand_pose = torch.randn(2, num_frames, dim_pose)
    points = torch.randn(2, 128, 3)
    mask = torch.randint(0, 2, (2, 128)).bool()
    assoc_point_indices = torch.randint(0, 128, (2,)) if condition_on_local_point_feature else None

    loss, (mse, kl, sdf, dist, smooth) = model(
        hand_pose,
        points,
        mask = mask,
        assoc_point_indices = assoc_point_indices,
        return_loss_breakdown = True
    )

    loss.backward()

    sampled = model.sample(points, mask = mask, assoc_point_indices = assoc_point_indices)
    assert sampled.shape == (2, num_frames, dim_pose)

@pytest.mark.parametrize('k_samples', (1, 4))
@pytest.mark.parametrize('encoder_dropout', (0.0, 0.1))
def test_iwae_and_self_attention_checkpoint(k_samples, encoder_dropout):
    fk = make_synthetic_hand_fk()
    model = DexSimple(
        dim_pose = fk.dim_pose,
        num_frames = 1,
        dim = 128,
        point_encoder = PointNet(dim = 128, num_attn_tokens = 16, attn_depth = 1, attn_heads = 4),
        cvae_dim_hiddens = (128, 256, 128),
        dim_extra_cond = 4,
        condition_on_local_point_feature = False,
        hand_fk = fk,
        kl_loss_weight = 1e-3,
        sdf_loss_weight = 100.0,
        distance_loss_weight = 1.0,
        joint_limit_loss_weight = 0.5,
        self_penetration_loss_weight = 1.0,
        prior_geom_loss_weight = 0.25,
        num_importance_samples = k_samples,
        encoder_dropout = encoder_dropout
    )
    model.set_pose_stats(torch.zeros(fk.dim_pose), torch.ones(fk.dim_pose) * 0.5)

    poses = torch.randn(4, fk.dim_pose) * 0.1
    poses[:, 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])
    # test grouped cloud_indices fast path (2 clouds x 2 grasps = 4)
    u_pts = torch.randn(2, 64, 3) * 0.08
    c_idx = torch.tensor([0, 0, 1, 1])
    extra = torch.randn(4, 4)

    loss, (mse, kl, sdf, dist, smooth) = model(
        poses, u_pts, extra_cond = extra, cloud_indices = c_idx, return_loss_breakdown = True
    )
    loss.backward()
    assert loss.isfinite() and model.cvae.last_ess >= 1.0

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = str(Path(tmp) / 'iwae.pt')
        model.save_checkpoint(ckpt, metadata = {'k': k_samples})
        loaded, meta = DexSimple.from_checkpoint(ckpt, hand_fk = fk)
        assert meta['k'] == k_samples
        assert loaded.num_importance_samples == k_samples
        sampled = loaded.sample(u_pts, extra_cond = extra, cloud_indices = c_idx)
        assert sampled.shape == (4, 1, fk.dim_pose)

def test_kinematics_mjcf_and_rotations():
    eul = torch.empty(4, 3).uniform_(-1.2, 1.2)
    R_ext = euler_xyz_to_matrix(eul, intrinsic = False)
    R_int = euler_xyz_to_matrix(eul, intrinsic = True)

    assert torch.allclose(einsum(R_ext, R_ext, 'b i k, b j k -> b i j'), repeat(torch.eye(3), 'i j -> b i j', b = 4), atol = 1e-5)
    assert torch.allclose(matrix_to_euler_xyz(R_ext, intrinsic = False), eul, atol = 1e-4)
    assert torch.allclose(matrix_to_euler_xyz(R_int, intrinsic = True), eul, atol = 1e-4)
    assert torch.allclose(euler_xyz_to_matrix(matrix_to_euler_xyz(R_ext, intrinsic = False), intrinsic = False), R_ext, atol = 1e-5)

    r6 = matrix_to_ortho6d(R_ext)
    R_rec = ortho6d_to_matrix(r6)
    assert torch.allclose(R_rec, R_ext, atol = 1e-5)

    t_angles = einx.multiply('t, c -> t c', torch.linspace(0., 1.2, 8), torch.tensor([0.5, 0.3, 0.8]))
    R_traj = rearrange(euler_xyz_to_matrix(t_angles, intrinsic = True), 't i j -> 1 t i j')
    opt_eul = optimize_continuous_euler(R_traj, intrinsic = True, steps = 50)
    assert torch.allclose(euler_xyz_to_matrix(opt_eul, intrinsic = True), R_traj, atol = 5e-2)

    # verify dynamic MJCF XML parsing with axisangle + euler + capsule/box geoms
    sample_xml = """<mujoco><worldbody>
      <body name="palm" pos="0 0 0">
        <geom type="box" pos="0 0 0.03" size="0.02 0.01 0.03" />
        <body name="f1" pos="0.01 0 0.06" axisangle="0 1 0 0.5">
          <joint name="j1" type="hinge" axis="1 0 0" range="0 1.5" />
          <geom type="capsule" pos="0 0 0.015" size="0.008 0.015" />
          <site name="f1_tip" pos="0 0 0.03" />
        </body>
        <body name="th" pos="-0.01 0 0.02" euler="0 0.4 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.0 0.0" />
          <geom type="capsule" pos="0 0 0.012" size="0.009 0.012" />
          <site name="th_tip" pos="0 0 0.024" />
        </body>
      </body>
    </worldbody></mujoco>"""

    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / 'mini_hand.xml'
        xml_path.write_text(sample_xml)
        fk = KinematicChainFK.from_mjcf(xml_path, root_body = 'palm', thumb_tip_site = 'th_tip', middle_tip_site = 'f1_tip')
        assert fk.num_joints == 2 and fk.dim_pose == 11 and fk.num_spheres > 0 and fk.num_contacts == 2
        pose = torch.zeros(2, 11, requires_grad = True)
        p_in = pose.clone()
        p_in[:, 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])
        geom = fk(p_in)
        geom.sphere_centers.sum().backward()
        assert pose.grad is not None
        palm, th, mf = fk.get_heading_keypoints(p_in.detach())
        assert palm.shape == th.shape == mf.shape == (2, 3)

def test_associate_and_debias():
    points = torch.randn(2, 128, 3)
    mask = torch.randint(0, 2, (2, 128)).bool()

    palm_center = torch.randn(2, 3)
    thumb_tip = torch.randn(2, 3)
    middle_finger_tip = torch.randn(2, 3)

    indices = associate_pose_with_object_point(palm_center, thumb_tip, middle_finger_tip, points, mask = mask)
    assert indices.shape == (2,) and (indices < 128).all()

    ray_pts = torch.tensor([[[0., 0., 0.05], [0., 0., 0.20]]])
    idx_front = associate_pose_with_object_point(
        torch.zeros(1, 3), torch.tensor([[0., 0., 0.02]]), torch.tensor([[0., 0., 0.02]]), ray_pts
    )
    assert idx_front.item() == 0

    counts = torch.randint(0, 10, (128,))
    sampled_indices = debias_sample(counts, 32)
    assert sampled_indices.shape == (32,) and (sampled_indices < 128).all()

def test_post_optimize():
    dim_pose = 25
    hand_fk = MockHandFK(dim_pose)

    hand_pose = torch.randn(2, dim_pose)
    surface_points = torch.randn(2, 128, 3)

    joint_limits = (torch.full((dim_pose,), -1.), torch.full((dim_pose,), 1.))

    refined = post_optimize(
        hand_pose,
        hand_fk,
        surface_points,
        joint_limits = joint_limits,
        steps = 2
    )

    assert refined.shape == hand_pose.shape and not refined.requires_grad

def test_seed_optimization_and_motion_planning():
    fk = make_synthetic_hand_fk()
    init_pose = torch.zeros(2, fk.dim_pose)
    init_pose[:, 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])
    pts = nn.functional.normalize(torch.randn(2, 64, 3), dim = -1) * 0.05
    nrms = nn.functional.normalize(pts, dim = -1)

    opt_g = optimize_grasp(init_pose, fk, pts, nrms, steps = 3)
    opt_a = optimize_articulation(init_pose, fk, pts, nrms, joint_axis = torch.tensor([0., 0., 1.]), steps = 3)
    assert opt_g.shape == init_pose.shape and opt_a.shape == init_pose.shape

    start_pose = init_pose.clone()
    start_pose[:, 2] -= 0.15
    traj_reach = plan_reaching_trajectory(start_pose, opt_g, fk, pts, num_steps = 6, opt_steps = 3)
    assert traj_reach.shape == (2, 6, fk.dim_pose)
    assert torch.allclose(traj_reach[:, 0], start_pose)
    assert torch.allclose(traj_reach[:, -1], opt_g)

    traj_lift = generate_lifting_trajectory(start_pose, opt_g, fk, pts, reach_steps = 5, lift_steps = 4, reach_opt_steps = 2)
    assert traj_lift.shape == (2, 9, fk.dim_pose)

    traj_arti = generate_articulation_trajectory(
        start_pose, opt_a, fk, pts,
        joint_axis = torch.tensor([0., 0., 1.]),
        joint_type = 'revolute',
        reach_steps = 5, arti_steps = 4, reach_opt_steps = 2
    )
    assert traj_arti.shape == (2, 8, fk.dim_pose)

def test_iterative_data_engine_and_eval_metrics():
    fk = make_synthetic_hand_fk()
    model = DexSimple(dim_pose = fk.dim_pose, num_frames = 1, condition_on_local_point_feature = True, hand_fk = fk)
    obj_pts = nn.functional.normalize(torch.randn(4, 64, 3), dim = -1) * 0.05
    obj_nrms = nn.functional.normalize(obj_pts, dim = -1)

    seed_obj = torch.tensor([0, 0, 1])
    seed_poses = torch.zeros(3, fk.dim_pose)
    seed_poses[:, 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])

    engine = IterativeDataEngine(
        model, fk, num_objects = 4, num_points = 64,
        simulator_critic = lambda oids, poses: torch.ones(len(oids), dtype = torch.bool)
    )
    engine.register_demonstrations(seed_obj, seed_poses, obj_pts)
    assert engine.object_counts.sum().item() == 3

    acc_obj, acc_poses, acc_pts = engine.propose_and_refine(obj_pts, num_samples = 4, post_opt_steps = 2, batch_size = 2)
    assert acc_poses.shape == (4, fk.dim_pose) and engine.object_counts.sum().item() == 7

    geom = fk(acc_poses)
    pen = compute_penetration(obj_pts[acc_obj], geom)
    n_ct, _ = compute_contact_ratio(obj_pts[acc_obj], geom.contact_points)
    q1 = compute_q1_score(geom, obj_pts[acc_obj], obj_nrms[acc_obj])
    h_mean, h_std, _ = compute_joint_entropy(fk.pose_to_joints(acc_poses), fk.joint_limits, num_bins = 100)
    assert pen.shape == (4,) and n_ct.shape == (4,) and q1.shape == (4,) and h_mean >= 0.0

def test_mesh_sdf_and_signed_post_optimize():
    import numpy as np

    # unit cube [-0.5, 0.5]^3 scaled to 0.08m -> half-extent 0.04m
    verts = np.array([
        [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5], [ 0.5,  0.5, -0.5], [-0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5,  0.5], [-0.5,  0.5,  0.5],
    ], dtype = np.float32)
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype = np.int32)
    msdf = MeshSDF([(verts, faces)], scale = 0.08)

    # center of cube is -0.04m inside; (0.06, 0, 0) is +0.02m outside
    q = torch.tensor([[[0.0, 0.0, 0.0], [0.06, 0.0, 0.0]]])
    sd = msdf.signed_distance(q)
    assert torch.allclose(sd, torch.tensor([[-0.04, 0.02]]), atol = 1e-5)

    # verify gradient pushes an interior point strictly outward (+x)
    p_in = torch.tensor([[[0.02, 0.0, 0.0]]], requires_grad = True)
    loss = msdf.sdf_loss(p_in, torch.tensor([0.01]), squared = True)
    loss.backward()
    assert p_in.grad[0, 0, 0].item() < 0.0  # -grad pushes +x outward!

    # verify MeshSDF.from_obj parses multi-face OBJ cleanly across numpy 1.x and 2.x
    obj_lines = [f'v {x} {y} {z}' for x, y, z in verts] + ['g cube'] + [f'f {a + 1} {b + 1} {c + 1}' for a, b, c in faces]
    with tempfile.TemporaryDirectory() as tmp:
        obj_file = Path(tmp) / 'cube.obj'
        obj_file.write_text('\n'.join(obj_lines))
        msdf_obj = MeshSDF.from_obj(obj_file, scale = 0.08)
        assert torch.allclose(msdf_obj.signed_distance(q), sd, atol = 1e-5)

    # verify post_optimize works with sdf_fn
    fk = make_synthetic_hand_fk()
    pose = torch.zeros(2, fk.dim_pose)
    pose[:, 3:9] = torch.tensor([1., 0., 0., 0., 1., 0.])
    pts = repeat(torch.from_numpy(verts * 0.08), 'n c -> b n c', b = 2)
    refined = post_optimize(
        pose, fk, pts, steps = 5, lr = 5e-3, sdf_loss_weight = 100.0, distance_loss_weight = 1.0,
        sdf_fn = lambda c, r: msdf.sdf_loss(c, r, squared = False, reduce = False).sum()
    )
    assert refined.shape == pose.shape and not refined.requires_grad
