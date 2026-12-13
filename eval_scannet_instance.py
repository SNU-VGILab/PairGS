from plyfile import PlyData, PlyElement
import numpy as np
import torch
import json
import os
import sys
from contextlib import redirect_stdout
from argparse import ArgumentParser
DEFAULT_SCENES = [
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00", "scene0140_00",
    "scene0200_00", "scene0347_00", "scene0400_00", "scene0590_00", "scene0645_00",
]


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

def sigmoid(x):  
    return 1 / (1 + np.exp(-x)) 

def calculate_iou(pred, gt, pred_cnt, gt_cnt):
    iou = torch.zeros((gt_cnt, pred_cnt))
    acc = torch.zeros((gt_cnt, pred_cnt))
    for cls in range(gt_cnt):
        for pred_cls in range(pred_cnt):
            intersection = torch.sum((pred == pred_cls) & (gt == cls))
            union = torch.sum((pred == pred_cls) | (gt == cls))
            total = torch.sum(gt == cls)
            iou[cls, pred_cls] = intersection / union if union > 0 else 0
            acc[cls, pred_cls] = intersection / total if total > 0 else 0
    return iou

def get_max_iou_mapping(iou):
    max_iou_values, max_iou_indices = torch.max(iou, axis=1)
    return max_iou_indices, max_iou_values

def calculate_miou_and_macc(pred_labels, gt_labels):

    mious = torch.zeros((pred_labels.shape[0]),device='cuda')

    gt_cnt = gt_labels.unique().shape[0]
    iou_values = torch.zeros((pred_labels.shape[0],gt_cnt),device='cuda')

    for i ,labels in enumerate(pred_labels):
        _, labels = torch.unique(labels, return_inverse=True)
        pred_cnt = labels.unique().shape[0]
        iou = calculate_iou(labels, gt_labels, pred_cnt, gt_cnt)
        max_iou_indices, max_iou_values = get_max_iou_mapping(iou)
        miou = torch.mean(max_iou_values)
        mious[i] = miou
        iou_values[i] = max_iou_values
   
    return mious, iou_values


def calculate_miou_and_macc2(pred_labels, gt_labels, mask):

    gt_cnt = gt_labels.unique().shape[0]
    new_pred_labels = torch.zeros_like(pred_labels)
    iou_indices = torch.zeros((pred_labels.shape[0],gt_cnt),device='cuda')
    iou_values = torch.zeros((pred_labels.shape[0],gt_cnt),device='cuda')

    for i ,labels in enumerate(pred_labels):
        uniques, new_labels = torch.unique(labels, return_inverse=True)
        new_pred_labels[i] = new_labels
        pred_cnt = uniques.shape[0]
        iou = calculate_iou(new_labels, gt_labels, pred_cnt, gt_cnt)
        max_iou_indices, max_iou_values = get_max_iou_mapping(iou)
        iou_indices[i] = max_iou_indices
        iou_values[i] = max_iou_values

    maxs, idxs = iou_values.max(dim=0)
    instance_masks = torch.zeros((gt_cnt,mask.shape[0]),device='cuda',dtype=torch.bool)
    for i in range(0,gt_cnt):
        level = idxs[i]
        new_max_label = iou_indices[level,i]
        instance_masks[i][mask] = new_pred_labels[level] == new_max_label

    miou = maxs.mean()
    return miou.unsqueeze(0), maxs.unsqueeze(0), instance_masks

def read_labels_from_ply(file_path):
    ply_data = PlyData.read(file_path)
    vertex_data = ply_data['vertex'].data
    points = np.vstack([vertex_data['x'], vertex_data['y'], vertex_data['z']]).T
    labels = vertex_data['label']
    return points, labels

def run_knn(points,gt_label):

    new_pred_label = gt_label.clone()

    noise_mask = (gt_label == -1)
    gt_labels = gt_label[~noise_mask]
    gt_points = points[~noise_mask]
    noise_points = points[noise_mask]
    num_points = len(noise_points)

    if num_points == 0 or gt_points.shape[0] == 0:
        return new_pred_label

    noise_label = torch.zeros(noise_points.shape[0],dtype=gt_label.dtype,device='cuda')

    batch_size = 1000

     ###knn
    for start in range(0, num_points, batch_size):
        end = min(start + batch_size, num_points)
        dist = torch.cdist(noise_points[start:end], gt_points)
        noise_label[start:end] = gt_labels[dist.argmin(dim=1)]

    new_pred_label[noise_mask] = noise_label
    new_pred_label[~noise_mask] = gt_label[~noise_mask]

    return new_pred_label

def noise_allocation(points,pred_label):

    new_pred_label = torch.zeros_like(pred_label)

    for lvl, lvl_labels in enumerate(pred_label):
        
        new_label = run_knn(points,lvl_labels)
        new_pred_label[lvl] = new_label
    
    return new_pred_label

def noise_allocation2(points,pred_label):

    points = torch.asarray(points,device='cuda')
    new_pred_label = torch.full_like(pred_label,-1)

    accum_label = torch.zeros_like(pred_label[0])

    for lvl, lvl_labels in enumerate(pred_label):

        unique_labels = torch.unique(accum_label)

        for lab in unique_labels:
            label_mask = (accum_label == lab)

            if not torch.all(lvl_labels[label_mask] == -1):
                new_label = run_knn(points[label_mask],lvl_labels[label_mask])
                new_pred_label[lvl,label_mask] = new_label
                accum_label[label_mask] = new_label + accum_label.max() + 1
    
    return new_pred_label

import colorsys
def generate_vivid_colors(n_clusters):
    colors = []
    for i in range(n_clusters):
        h =  i / n_clusters  # Hue ∈ [0, 1)
        s = 1  # Saturation ∈ [0.9, 1.0]
        v = 1 # Value ∈ [0.9, 1.0]
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append([r, g, b])

    colors = torch.tensor(colors, dtype=torch.float32, device="cuda")  # [n_clusters,3]                                   # [n_clusters,3]
    return colors

def save_pc(path, xyz: torch.Tensor, color: torch.Tensor):
    # to CPU numpy
    xyz = xyz.detach().cpu().numpy().astype(np.float32)      # (N,3)
    col = color.detach().cpu().numpy()                        # (N,3)
    # Scale colors from [0, 1] to [0, 255] when needed.
    if col.max() <= 1.0: col = (col * 255.0)
    col = np.clip(col, 0, 255).astype(np.uint8)

    N = xyz.shape[0]
    vertex = np.empty(N, dtype=[('x','f4'),('y','f4'),('z','f4'),
                                ('red','u1'),('green','u1'),('blue','u1')])
    vertex['x'], vertex['y'], vertex['z'] = xyz[:,0], xyz[:,1], xyz[:,2]
    vertex['red'], vertex['green'], vertex['blue'] = col[:,0], col[:,1], col[:,2]

    el = PlyElement.describe(vertex, 'vertex', comments=['xyz+rgb'])
    PlyData([el], text=False).write(path)   # binary_little_endian

def save_colored_ply(points, instance_masks, output_path):

    with torch.no_grad():
        os.makedirs(output_path,exist_ok=True)
        device = instance_masks.device

        n_instance = instance_masks.shape[0]
        print(f"instance # : {n_instance}")
        
        if n_instance == 0:
            return
        
        color_tensor  = generate_vivid_colors(n_instance).to(device)
        cluster_colors = torch.zeros((points.shape[0],3),dtype=torch.float32,device=device)

        for i,mask in enumerate(instance_masks):
            cluster_colors[mask] = color_tensor[i]

        save_pc(f"{output_path}/instance_pt.ply",points, cluster_colors)     

def run_evaluation(args):

    dataset_names = args.scenes

    scene_mious = []
    scene_m25s = []
    scene_m50s = []


    for dataset_name in dataset_names:
        GT_pcd_path = os.path.join(args.gt_root, dataset_name)
        output_path = os.path.join(args.output_path, dataset_name)

        file_path = os.path.join(GT_pcd_path, f"{dataset_name}_vh_clean_2.labels.ply")
        
        points, _ = read_labels_from_ply(file_path)
        seg_path = os.path.join(GT_pcd_path, f"{dataset_name}_vh_clean_2.0.010000.segs.json")

        with open(seg_path, 'r') as file:
            data = json.load(file)
        seg_indices = data['segIndices']

        agg_path = os.path.join(GT_pcd_path,f"{dataset_name}_vh_clean.aggregation.json")
        with open(agg_path, 'r') as file:
            data = json.load(file)
        segGroups = data['segGroups']
        label2points = []
        for object in segGroups:
            label2points.append(object['segments'])
        points2label = {}
        for idx,f in enumerate(label2points):
            for point_id in f:
                points2label[point_id] = idx
        GT_instance_label = []
        for indices in seg_indices:
            if indices in points2label.keys():
                GT_instance_label.append(points2label[indices])
            else:
                GT_instance_label.append(-1)

        GT_instance_label = torch.tensor(GT_instance_label,device='cuda')

        # (4) load gaussian ply file
        model_path = os.path.join(args.gaussian_root, dataset_name)

        ply_path = os.path.join(
            model_path, "point_cloud", f"iteration_{args.iteration}", "point_cloud.ply"
        )
        ply_data = PlyData.read(ply_path)

        vertex_data = ply_data['vertex'].data
        opacity = sigmoid(vertex_data["opacity"])

        ignored_pts = opacity < 0.1
        GT_instance_label[ignored_pts] = -1
        #print(f"rate : {ignored_pts.sum() / ignored_pts.shape[0]} ")

        label_path = os.path.join(
            output_path, f"chkpnt{args.iteration}_clusterlabel_{args.feature_level}.pth"
        )
        cluster_labels_part = torch.load(label_path, weights_only=True)
        prun_path = os.path.join(
            output_path, f"chkpnt{args.iteration}_prunmask_{args.feature_level}.pth"
        )
        prun_mask = torch.load(prun_path, weights_only=True)
        cluster_labels = torch.full((cluster_labels_part.shape[0],prun_mask.shape[0]),-1,dtype=cluster_labels_part.dtype,device=prun_mask.device)
        cluster_labels[:,~prun_mask] = cluster_labels_part

        points = torch.asarray(points,device='cuda')

        if args.is_tree:
            cluster_labels = noise_allocation2(points,cluster_labels)
        else:
            cluster_labels = noise_allocation(points,cluster_labels)

        mask = GT_instance_label >= 0

        if args.is_tree:
            miou, ious, instance_masks = calculate_miou_and_macc2(cluster_labels[:,mask], GT_instance_label[mask],mask)

        else:
            miou, ious = calculate_miou_and_macc(cluster_labels[:,mask], GT_instance_label[mask])
            if args.visualize:
                # Visualize the level-0 prediction, which is the reported result.
                _, _, instance_masks = calculate_miou_and_macc2(cluster_labels[:1,mask], GT_instance_label[mask],mask)

        if args.visualize:
            save_colored_ply(points[mask], instance_masks[:, mask], os.path.join(output_path, "visual"))

        m50 = torch.sum(ious > 0.5, dim=1) / ious.shape[1] 
        m25 = torch.sum(ious > 0.25, dim=1) / ious.shape[1] 
        print(dataset_name)
        print(f'mIoU: {miou.cpu() * 100}')
        print(f'm50: {m50.cpu() * 100}')
        print(f'm25: {m25.cpu() * 100}')
        print('==============================================')
        scene_mious.append(miou.cpu() * 100)
        scene_m25s.append(m25.cpu() * 100)
        scene_m50s.append(m50.cpu() * 100)

    np.set_printoptions(formatter={'float_kind': lambda x: f"{x:.2f}"})
    print('total')
    print(f'mIoU: {np.mean(np.array(scene_mious), axis=0)}')
    print(f'm50: {np.mean(np.array(scene_m50s),axis=0)}')
    print(f'm25: {np.mean(np.array(scene_m25s),axis=0)}')


if __name__ == "__main__":

    parser = ArgumentParser(description="ScanNet instance segmentation evaluation")
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--gt_root", required=True, type=str)
    parser.add_argument("--gaussian_root", required=True, type=str)
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--feature_level", default=3, type=int)
    tree_group = parser.add_mutually_exclusive_group()
    tree_group.add_argument("--is_tree", dest="is_tree", action="store_true",
                            help="Pick the best-matching tree level per GT instance")
    tree_group.add_argument("--no_tree", dest="is_tree", action="store_false",
                            help="Evaluate each level independently (default)")
    parser.set_defaults(is_tree=False)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--summary_path", type=str, default="")
    args = parser.parse_args()

    args.output_path = os.path.abspath(args.output_path)
    os.makedirs(args.output_path, exist_ok=True)

    summary_path = args.summary_path
    if not summary_path:
        summary_path = os.path.join(args.output_path, "eval_instance.txt")
    else:
        summary_path = os.path.abspath(summary_path)
        summary_dir = os.path.dirname(summary_path)
        if summary_dir:
            os.makedirs(summary_dir, exist_ok=True)

    with open(summary_path, "w", encoding="utf-8") as summary_file:
        tee = Tee(sys.stdout, summary_file)
        with redirect_stdout(tee):
            run_evaluation(args)
            print(f"[saved] {summary_path}")
