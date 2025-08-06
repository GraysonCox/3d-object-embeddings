# 1. Imports
import torch
import numpy as np
import open3d as o3d
from pointnet2.models.pointnet2_cls_ssg import PointNet2ClassificationSSG

# 2. Load pretrained model
model = PointNet2ClassificationSSG(num_classes=40)
checkpoint = torch.load(
    # "pointnet2/pretrained/modelnet40_cls_ssg.pth", map_location="cpu"
    "pointnet2/pretrained/best_model.pth", map_location="cpu"

)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 3. Load and process a point cloud
pcd = o3d.io.read_point_cloud("../data/example.ply")
pts = np.asarray(pcd.points).astype(np.float32)

# Uniformly sample or pad to 1024 points
N = 1024
if pts.shape[0] > N:
    idx = np.random.choice(pts.shape[0], N, replace=False)
    pts = pts[idx]
elif pts.shape[0] < N:
    pad = np.zeros((N - pts.shape[0], 3), dtype=np.float32)
    pts = np.vstack([pts, pad])
pts = torch.from_numpy(pts).unsqueeze(0)  # (1, N, 3)


# 4. Modify model forward to get embedding (skip classifier head)
def extract_embedding(model, pts):
    sa0_out = model.sa1(pts.transpose(1, 2))
    sa1_out = model.sa2(sa0_out[0], sa0_out[1])
    sa2_out = model.sa3(sa1_out[0], sa1_out[1])
    return sa2_out[1].squeeze().detach().numpy()  # (1024,)


embedding = extract_embedding(model, pts)
print("Embedding shape:", embedding.shape)
