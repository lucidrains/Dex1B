<img src="./fig3.png" width="400px"></img>

## Dex1B (wip)

Implementation of **DexSimple** (with Importance Weighted Autoencoders and bottleneck self-attention in PointNet) and the iterative data generation pipeline from [Dex1B: Learning with 1B Demonstrations for Dexterous Manipulation](https://arxiv.org/abs/2506.17198).

## Install

```bash
$ pip install Dex1B
```

## Usage

```python
import torch
from Dex1B import DexSimple

model = DexSimple(
    dim_pose = 31,
    num_frames = 1,
    num_importance_samples = 4,
    condition_on_local_point_feature = False
)

hand_pose = torch.randn(2, 1, 31)
points = torch.randn(2, 1024, 3)

# forward loss

loss = model(hand_pose, points)
loss.backward()

# sample hand poses

sampled_pose = model.sample(points) # (2, 1, 31)
```

Condition on associated local object point feature for debiased data generation:

```python
import torch
from Dex1B import DexSimple, associate_pose_with_object_point, debias_sample

model = DexSimple(
    dim_pose = 31,
    num_importance_samples = 4,
    condition_on_local_point_feature = True
)

points = torch.randn(2, 1024, 3)
hand_pose = torch.randn(2, 1, 31)

# associate hand pose with object point along heading direction

assoc_point_indices = associate_pose_with_object_point(
    palm_center = torch.randn(2, 3),
    thumb_tip = torch.randn(2, 3),
    middle_finger_tip = torch.randn(2, 3),
    points = points
)

loss = model(hand_pose, points, assoc_point_indices = assoc_point_indices)
loss.backward()

# debiased sampling - sample associated points inversely proportional to frequency counts

counts = torch.randint(0, 50, (1024,))
sampled_point_indices = debias_sample(counts, num_samples = 32)
```

Gradient post-optimization on sampled poses:

```python
import torch
from einops import rearrange
from Dex1B import post_optimize, HandGeometry

class HandFK(torch.nn.Module):
    def __init__(self, dim_pose = 31):
        super().__init__()
        self.fc = torch.nn.Linear(dim_pose, 16 * 3)

    def forward(self, pose):
        centers = rearrange(self.fc(pose), 'b (m c) -> b m c', c = 3)
        radii = torch.full((16,), 0.02, device = pose.device)
        return HandGeometry(centers, radii)

hand_pose = torch.randn(2, 31)
surface_points = torch.randn(2, 1024, 3)

refined_pose = post_optimize(
    hand_pose,
    hand_fk = HandFK(dim_pose = 31),
    surface_points = surface_points,
    steps = 100
)
```

## Training

Downloads and caches DexGraspNet (~235 MB) if not already present, then starts training:

```bash
$ uv run train_dexsimple.py
```

## Citations

```bibtex
@inproceedings{ye2025dex1b,
    title   = {Dex1B: Learning with 1B Demonstrations for Dexterous Manipulation},
    author  = {Ye, Jianglong and Wang, Keyi and Yuan, Chengjing and Yang, Ruihan and Li, Yiquan and Zhu, Jiyue and Qin, Yuzhe and Zou, Xueyan and Wang, Xiaolong},
    booktitle = {Robotics: Science and Systems (RSS)},
    year    = {2025}
}
```

```bibtex
@inproceedings{burda2016iwae,
    title     = {Importance Weighted Autoencoders},
    author    = {Yuri Burda and Roger Grosse and Ruslan Salakhutdinov},
    booktitle = {International Conference on Learning Representations (ICLR)},
    year      = {2016},
    eprint    = {1509.00519},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/1509.00519},
}
```

```bibtex
@misc{wu2024pointtransformerv3simpler,
    title   = {Point Transformer V3: Simpler, Faster, Stronger},
    author  = {Xiaoyang Wu and Li Jiang and Peng-Shuai Wang and Zhijian Liu and Xihui Liu and Yu Qiao and Wanli Ouyang and Tong He and Hengshuang Zhao},
    year    = {2024},
    eprint  = {2312.10035},
    archivePrefix = {arXiv},
    primaryClass = {cs.CV},
    url     = {https://arxiv.org/abs/2312.10035},
}
```
