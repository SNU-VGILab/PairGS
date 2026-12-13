import os
import sys
from plyfile import PlyData, PlyElement
import torch.nn.functional as F
import numpy as np
import torch
import json
from contextlib import redirect_stdout
import colorsys
from argparse import ArgumentParser
import utils.scannet200_constraint as scan200


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEXT_FEATURE_PATH = os.path.join(PROJECT_ROOT, "assets", "text_features.json")
DEFAULT_TEXT_FEATURE_SCANNET200_PATH = os.path.join(
    PROJECT_ROOT, "assets", "text_features_scannet200.json"
)
DEFAULT_SCENES = [
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00", "scene0140_00",
    "scene0200_00", "scene0347_00", "scene0400_00", "scene0590_00", "scene0645_00",
]

EVAL_CONFIGS_ALL = (
    {"name": "class10", "class_count": 10, "eval_scan200": False},
    {"name": "class15", "class_count": 15, "eval_scan200": False},
    {"name": "class19", "class_count": 19, "eval_scan200": False},
    {"name": "scannet200", "class_count": 0, "eval_scan200": True},
)

# ==== Pastel-but-separable palette ====
LIGHT_GRAY = (235, 235, 235)  # unlabeled / unused

# Remapped id 1..10 ↔ [wall, floor, bed, chair, sofa, table, door, window, bookshelf, toilet]
COLOR_MAP_1_TO_10 = {
    1:  (210, 200, 225),  # wall       #EAE7E2
    2:  (216, 184, 146),  # floor      #D8B892
    3:  (243, 166, 217),  # bed        #F3A6D9
    4:  ( 57, 193, 114),  # chair      #39C172
    5:  (255, 127,  80),  # sofa       #FF7F50
    6:  ( 74, 168, 255),  # table      #4AA8FF
    7:  (255, 194,  71),  # door       #FFC247
    8:  ( 92, 217, 229),  # window     #5CD9E5
    9:  (167, 224,  70),  # bookshelf  #A7E046
    10: (169, 140, 243),  # toilet     #A98CF3
}

def labels_to_rgb(remapped_labels_np, color_map_1_to_10, default_gray):
    N = remapped_labels_np.shape[0]
    rgb = np.zeros((N, 3), dtype=np.uint8)
    rgb[:] = np.array(default_gray, dtype=np.uint8)
    for k, color in color_map_1_to_10.items():
        rgb[remapped_labels_np == k] = np.array(color, dtype=np.uint8)
    return rgb


def write_colored_ply(points_np, colors_np, out_path):
    assert points_np.shape[0] == colors_np.shape[0]
    N = points_np.shape[0]
    vertices = np.empty(N, dtype=[
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')
    ])
    vertices['x'] = points_np[:, 0].astype(np.float32)
    vertices['y'] = points_np[:, 1].astype(np.float32)
    vertices['z'] = points_np[:, 2].astype(np.float32)
    vertices['red']   = colors_np[:, 0]
    vertices['green'] = colors_np[:, 1]
    vertices['blue']  = colors_np[:, 2]
    el = PlyElement.describe(vertices, 'vertex')
    PlyData([el], text=False).write(out_path)

nyu40_dict = {
    0: "unlabeled", 1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "window", 10: "bookshelf",
    11: "picture", 12: "counter", 13: "blinds", 14: "desk", 15: "shelves",
    16: "curtain", 17: "dresser", 18: "pillow", 19: "mirror", 20: "floormat",
    21: "clothes", 22: "ceiling", 23: "books", 24: "refrigerator", 25: "television",
    26: "paper", 27: "towel", 28: "showercurtain", 29: "box", 30: "whiteboard",
    31: "person", 32: "nightstand", 33: "toilet", 34: "sink", 35: "lamp",
    36: "bathtub", 37: "bag", 38: "otherstructure", 39: "otherfurniture", 40: "otherprop"
}

# ScanNet 20 classes (subset of NYU40)
scannet19_dict = {
    1: "wall", 2: "floor", 3: "cabinet", 4: "bed", 5: "chair",
    6: "sofa", 7: "table", 8: "door", 9: "window", 10: "bookshelf",
    11: "picture", 12: "counter", 14: "desk", 16: "curtain",
    24: "refrigerator", 28: "shower curtain", 33: "toilet", 34: "sink",
    36: "bathtub", # 39: "otherfurniture"
}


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

import numpy as np  
def sigmoid(x):  
    return 1 / (1 + np.exp(-x)) 

import numpy as np  

def get_points_label(query_text_feats,updated_gt_labels,cluster_feats,cluster_labels):
    
    points_label = torch.zeros((len(cluster_feats),updated_gt_labels.shape[0]),dtype=torch.long,device='cuda')
    points_sim =  torch.zeros((len(cluster_feats),updated_gt_labels.shape[0]),dtype=torch.float32,device='cuda')

    for lvl, feats in enumerate(cluster_feats):
        for label, feat in feats.items():
            sim = query_text_feats @ feat.T
            val , idx = torch.max(sim,dim=0)
            cluster_mask = (cluster_labels[lvl] == label)
            update_mask = (points_sim[lvl] < val) & cluster_mask
            points_sim[lvl,update_mask] = val
            points_label[lvl,update_mask] = idx + 1

    #print((points_sim==0).sum()/points_sim.shape[0])
    #points_label[:,non_label_mask] = 0

    return points_label


def get_points_label2(query_text_feats,updated_gt_labels,cluster_feats,cluster_labels):

    point_sim = torch.zeros((updated_gt_labels.shape[0],query_text_feats.shape[0]),dtype=torch.float32,device='cuda')
    for lvl, feats in enumerate(cluster_feats):
        
        point_feats = torch.zeros((updated_gt_labels.shape[0],512),dtype=torch.float32,device='cuda')

        for key, feat in feats.items():
            point_feats[cluster_labels[lvl] == key] = feat

        zero_mask = torch.all(point_feats ==0,dim=1)

        point_sim[~zero_mask] += (point_feats @ query_text_feats.T)[~zero_mask]
        # if (~zero_mask).sum() !=0:
        #     result = (point_feats @ query_text_feats.T)[~zero_mask]
        #     result = (result - result.min(dim=0)[0]) / (result.max(dim=0)[0] - result.min(dim=0)[0]) 
        #     point_sim[~zero_mask] += result

    val , idx = point_sim.max(dim=1)
    points_label = idx +1

    return points_label.unsqueeze(0)

def generate_vivid_colors(n_clusters):
    colors = []
    for i in range(n_clusters):
        h =  torch.rand(1).item()  # Hue ∈ [0, 1)
        s = 1  # Saturation ∈ [0.9, 1.0]
        v = 1 # Value ∈ [0.9, 1.0]
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append([r, g, b])

    colors = torch.tensor(colors, dtype=torch.float32, device="cuda")  # [n_clusters,3]                                   # [n_clusters,3]
    return (colors - 0.5) / 0.282095

def save_colored_ply(index,gaussians, gt_labels, pred_labels, cluster_labels, output_path,remove_noise = False):

    with torch.no_grad():
        os.makedirs(output_path,exist_ok=True)

        device = gt_labels.device

        ###cluster coloring
        unique_labels = cluster_labels.unique()
        n_clusters = (unique_labels).shape[0]
        print(f"cluster # : {n_clusters}, {cluster_labels.min()}")
        if n_clusters == 0:
            return
        color_tensor  = generate_vivid_colors(n_clusters).to(device)
        cluster_colors = torch.zeros((cluster_labels.shape[0],3),dtype=torch.float32,device=device)
        
        for i,lab in enumerate(unique_labels):
            cluster_colors[cluster_labels==lab] = color_tensor[i]
        
        xyz = gaussians.get_xyz
        save_pc(f"{os.path.dirname(output_path)}/cluster_pt_{index}.ply",xyz,cluster_colors * 0.282095 + 0.5)

        ###label coloring
        unique_labels = gt_labels.unique()
        n_clusters = (unique_labels).shape[0]
        print(f"label # : {n_clusters}, {gt_labels.min()}")
        if n_clusters == 0:
            return
        color_tensor  = generate_vivid_colors(n_clusters).to(device)
        gt_colors = torch.zeros((gt_labels.shape[0],3),dtype=torch.float32,device=device)
        pred_colors = torch.zeros((gt_labels.shape[0],3),dtype=torch.float32,device=device)

        for i,lab in enumerate(unique_labels):
            gt_colors[gt_labels==lab] = color_tensor[i]
            pred_colors[pred_labels==lab] = color_tensor[i]
        
        noise_mask = (gt_labels == 0)
        if noise_mask.any():
            gt_colors[noise_mask] = - 0.5 /  0.282095

        noise_mask = (pred_labels == 0)
        if noise_mask.any():
            pred_colors[noise_mask] = - 0.5 /  0.282095

        # Update scene colors.
        xyz = gaussians.get_xyz
        color = gaussians.get_features_dc
        color[:, 0,:] = gt_colors
        rest = gaussians.get_features_rest
        rest[:] = 0

        if remove_noise:
            gaussians.prune_points(noise_mask)
            xyz = gaussians.get_xyz
            gt_colors = gt_colors[~noise_mask]
            pred_colors = pred_colors[~noise_mask]

        gaussians.save_ply(f"{output_path}/gt_gaussian.ply")
        save_pc(f"{output_path}/gt_pt.ply",xyz,gt_colors * 0.282095 + 0.5)

        gaussians.save_ply(f"{output_path}/pred_gaussian.ply")
        save_pc(f"{output_path}/pred_pt.ply",xyz,pred_colors * 0.282095 + 0.5)

        

def read_labels_from_ply(file_path):
    ply_data = PlyData.read(file_path)
    vertex_data = ply_data['vertex'].data
    points = np.vstack([vertex_data['x'], vertex_data['y'], vertex_data['z']]).T
    labels = vertex_data['label']
    return points, labels

def calculate_metrics(gt, pred, total_classes):
    pred = pred.clone()
    pred[:, gt == 0] = 0
 
    #print(f"zero rate : {(gt == 0).sum()/gt.shape[0]}")

    lvl_len = pred.shape[0]
    ious = torch.zeros((lvl_len,total_classes))

    intersection = torch.zeros((lvl_len,total_classes))
    union = torch.zeros((lvl_len,total_classes))
    correct = torch.zeros((lvl_len,total_classes))
    total = torch.zeros((lvl_len,total_classes))
    
    for cls in range(1, total_classes):
        intersection[:,cls] = torch.sum(((gt == cls) & (pred == cls)),dim=1)
        union[:,cls] = torch.sum(((gt == cls) | (pred == cls)),dim=1)
        correct[:,cls] = torch.sum((gt == cls) & (pred == cls),dim=1)
        total[:,cls] = torch.sum(gt == cls)

    valid_union = union != 0
    ious[valid_union] = intersection[valid_union] / union[valid_union]

    gt_classes = torch.unique(gt)
    valid_gt_classes = gt_classes[gt_classes != 0]

    ious = ious.cuda()
    ious = ious[:,valid_gt_classes]
    mean_iou = ious.mean(dim=1)

    valid_mask = gt != 0
    correct_predictions = torch.sum((gt == pred) & valid_mask, dim=1)
    total_valid_points = torch.sum(valid_mask)
    mean_total_accuracy = correct_predictions / total_valid_points if total_valid_points > 0 else float('nan')

    class_accuracy = correct / total

    class_accuracy = class_accuracy.cuda()
    mean_class_accuracy = class_accuracy[:,valid_gt_classes].mean(dim=1)

    return ious, mean_iou, mean_total_accuracy, mean_class_accuracy

import torch, numpy as np
from plyfile import PlyData, PlyElement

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

def run_knn(points,gt_label):

    new_pred_label = torch.zeros_like(gt_label)

    noise_mask = (gt_label == -1)
    gt_labels = gt_label[~noise_mask]
    gt_points = points[~noise_mask]
    noise_points = points[noise_mask]
    num_points = len(noise_points)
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

    points = torch.asarray(points,device='cuda')

    new_pred_label = torch.zeros_like(pred_label)

    for lvl, lvl_labels in enumerate(pred_label):

        new_label = run_knn(points,lvl_labels)
        new_pred_label[lvl] = new_label
    return new_pred_label
    
def noise_allocation2(points,pred_label):

    points = torch.asarray(points,device='cuda')
    #gs_cov = torch.asarray(gaussians.get_covariance(1,True),device='cuda')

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


def build_eval_configs(args):
    if args.class_all:
        return list(EVAL_CONFIGS_ALL)

    if args.eval_scan200:
        return [{"name": "scannet200", "class_count": 0, "eval_scan200": True}]

    if args.class_count > 0:
        return [{
            "name": f"class{args.class_count}",
            "class_count": args.class_count,
            "eval_scan200": False,
        }]

    return [{"name": "nyu40", "class_count": 0, "eval_scan200": False}]


def get_summary_path(output_path, eval_config):
    return os.path.join(output_path, f"eval_semantic_{eval_config['name']}.txt")


def get_target_config(eval_scan200, class_count, args):
    if eval_scan200:
        target_id = scan200.VALID_CLASS_IDS_200
        target_label = scan200.CLASS_LABELS_200
        target_dict = {target_id[i]: target_label[i] for i in range(len(target_id))}
        json_path = args.text_feature_scannet200_path
    else:
        if class_count == 19:
            target_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36]
        elif class_count == 15:
            target_id = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 33, 34]
        elif class_count == 10:
            target_id = [1, 2, 4, 5, 6, 7, 8, 9, 10, 33]
        else:
            target_id = [i for i in range(1, 38)]

        target_dict = {key: nyu40_dict[key] for key in target_id}
        json_path = args.text_feature_path

    return target_id, list(target_dict.values()), json_path


def summarize_results(scene_mious, scene_m25s, scene_m50s, scene_mTAccs, scene_mCAccs):
    np.set_printoptions(formatter={"float_kind": lambda x: f"{x:.2f}"})

    scene_mious = np.array(scene_mious)
    scene_m25s = np.array(scene_m25s)
    scene_m50s = np.array(scene_m50s)
    scene_mTAccs = np.array(scene_mTAccs)
    scene_mCAccs = np.array(scene_mCAccs)

    summary = {
        "mious": np.mean(scene_mious, axis=0),
        "mTAcc": np.mean(scene_mTAccs, axis=0),
        "mCAcc": np.mean(scene_mCAccs, axis=0),
        "m25": np.mean(scene_m25s, axis=0),
        "m50": np.mean(scene_m50s, axis=0),
    }

    print('==============================================')
    print("[total]")
    print(f"mious: {summary['mious']}")
    print(f"m25: {summary['m25']}")
    print(f"m50: {summary['m50']}")
    print(f"mCAcc: {summary['mCAcc']}")

    return summary


def write_aggregate_summary(output_path, results):
    aggregate_path = os.path.join(output_path, "eval_semantic_all.txt")
    with open(aggregate_path, "w", encoding="utf-8") as aggregate_file:
        for name, summary_path, summary in results:
            aggregate_file.write(f"[{name}]\n")
            aggregate_file.write(f"file: {os.path.basename(summary_path)}\n")
            aggregate_file.write(f"mious: {summary['mious']}\n")
            aggregate_file.write(f"m25: {summary['m25']}\n")
            aggregate_file.write(f"m50: {summary['m50']}\n")
            aggregate_file.write(f"mCAcc: {summary['mCAcc']}\n")
            aggregate_file.write("\n")

    print(f"[saved] {aggregate_path}")


def run_single_evaluation(args, eval_config):
    from gaussian_renderer import GaussianModel

    eval_scan200 = eval_config["eval_scan200"]
    class_count = eval_config["class_count"]

    scene_list = args.scenes
    scene_mious = []
    scene_m25s = []
    scene_m50s = []
    scene_mTAccs = []
    scene_mCAccs = []

    target_id, target_names, json_path = get_target_config(eval_scan200, class_count, args)

    with open(json_path, 'r', encoding="utf-8") as f:
        data_loaded = json.load(f)
    all_texts = list(data_loaded.keys())
    text_features = torch.from_numpy(np.array(list(data_loaded.values()))).to(torch.float32)

    for scan_name in scene_list:

        output_path = os.path.join(args.output_path, scan_name)
        if eval_scan200:
            gt_path = os.path.join(args.scannet200_gt_root, f"{scan_name}.ply")
        else:
            gt_path = os.path.join(
                args.gt_root, scan_name, f"{scan_name}_vh_clean_2.labels.ply"
            )

        langfeat_path = os.path.join(
            output_path, f"chkpnt{args.iteration}_clusterfeat_{args.feature_level}.pth"
        )
        cluster_feats = torch.load(langfeat_path,weights_only=True)
        label_path = os.path.join(
            output_path, f"chkpnt{args.iteration}_clusterlabel_{args.feature_level}.pth"
        )
        cluster_labels_part = torch.load(label_path,weights_only=True)
        prun_path = os.path.join(
            output_path, f"chkpnt{args.iteration}_prunmask_{args.feature_level}.pth"
        )
        prun_mask = torch.load(prun_path,weights_only=True)
        cluster_labels = torch.full((cluster_labels_part.shape[0],prun_mask.shape[0]),-1,dtype=cluster_labels_part.dtype,device=prun_mask.device)
        cluster_labels[:,~prun_mask] = cluster_labels_part

        points, labels = read_labels_from_ply(gt_path)

        target_id_mapping = {value: index + 1 for index, value in enumerate(target_id)}
        updated_labels = np.zeros_like(labels)
        for original_value, new_value in target_id_mapping.items():
            updated_labels[labels == original_value] = new_value
        updated_gt_labels = torch.from_numpy(updated_labels.astype(np.int64)).cuda()
        unlabeled_mask = updated_gt_labels == 0
        
        model_path = os.path.join(args.model_path, scan_name)

        ply_path = os.path.join(
            model_path, "point_cloud", f"iteration_{args.iteration}", "point_cloud.ply"
        )
        ply_data = PlyData.read(ply_path)

        vertex_data = ply_data['vertex'].data
        opacity = sigmoid(vertex_data["opacity"])
        ignored_pts = opacity < 0.1
        updated_gt_labels[ignored_pts] = 0

        query_text_feats = torch.zeros(len(target_names), 512).cuda()
        for i, text in enumerate(target_names):
            feat = text_features[all_texts.index(text)].unsqueeze(0)
            query_text_feats[i] = feat

        query_text_feats = F.normalize(query_text_feats, dim=1, p=2)
        gaussians = GaussianModel(3)
        gaussians.load_ply(ply_path)

        if args.is_tree:
            cluster_labels = noise_allocation2(gaussians.get_xyz,cluster_labels)
        else:
            cluster_labels = noise_allocation(gaussians.get_xyz,cluster_labels)

        if args.is_tree:
            points_label = get_points_label2(query_text_feats,updated_gt_labels,cluster_feats,cluster_labels)
        else:
            points_label = get_points_label(query_text_feats,updated_gt_labels,cluster_feats,cluster_labels)

        ious, mean_iou, mean_total_acc, mean_class_acc = calculate_metrics(updated_gt_labels, points_label, total_classes=len(target_names)+1)

        if args.visualize:
            points_label[0][unlabeled_mask] = 0
            out_dir = f"{output_path}/visual/class_{len(target_id)}"
            os.makedirs(out_dir,exist_ok=True)
            points_label = points_label.detach().cpu().numpy()
            pred_rgb = labels_to_rgb(points_label[0], COLOR_MAP_1_TO_10, LIGHT_GRAY)
            pred_out = os.path.join(out_dir, f"{scan_name}_pred_colored.ply")
            write_colored_ply(points, pred_rgb, pred_out)
            print(f"[Pred Colored PLY] saved to {pred_out}")

        if isinstance(mean_iou, torch.Tensor):
            mean_iou = mean_iou.cpu() * 100
            mean_total_acc = mean_total_acc.cpu() * 100
            mean_class_acc = mean_class_acc.cpu() * 100
        else:
             mean_iou = mean_iou * 100
             mean_total_acc = mean_total_acc * 100
             mean_class_acc = mean_class_acc * 100

        m25 = ((ious > 0.25).sum(dim=1) / ious.shape[1]) * 100
        m50 = ((ious > 0.5).sum(dim=1) / ious.shape[1]) * 100

        scene_mious.append(mean_iou)
        scene_m25s.append(m25.cpu())
        scene_m50s.append(m50.cpu())
        scene_mTAccs.append(mean_total_acc)
        scene_mCAccs.append(mean_class_acc)
        print(f"Scene: {scan_name}")
        print(f"mIoU: {mean_iou}")
        print(f"mTAcc: {mean_total_acc}")
        print(f"mCAcc: {mean_class_acc}")
        print('==============================================')

    return summarize_results(scene_mious, scene_m25s, scene_m50s, scene_mTAccs, scene_mCAccs)

if __name__ == "__main__":

    parser = ArgumentParser(description="ScanNet semantic segmentation evaluation")
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--gt_root", required=True, type=str)
    parser.add_argument("--scannet200_gt_root", default="", type=str)
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--feature_level", default=3, type=int)
    parser.add_argument("--text_feature_path", default=DEFAULT_TEXT_FEATURE_PATH, type=str)
    parser.add_argument(
        "--text_feature_scannet200_path",
        default=DEFAULT_TEXT_FEATURE_SCANNET200_PATH,
        type=str,
    )
    tree_group = parser.add_mutually_exclusive_group()
    tree_group.add_argument("--is_tree", dest="is_tree", action="store_true")
    tree_group.add_argument("--no_tree", dest="is_tree", action="store_false")
    parser.set_defaults(is_tree=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--eval_scan200", action="store_true")
    parser.add_argument("--class_count", default=0, type=int)
    parser.add_argument("--class_all", action="store_true")
    args = parser.parse_args()

    args.output_path = os.path.abspath(args.output_path)
    os.makedirs(args.output_path, exist_ok=True)

    eval_configs = build_eval_configs(args)
    results = []

    for eval_config in eval_configs:
        summary_path = get_summary_path(args.output_path, eval_config)
        with open(summary_path, "w", encoding="utf-8") as summary_file:
            tee = Tee(sys.stdout, summary_file)
            with redirect_stdout(tee):
                print(f"[eval_config] {eval_config['name']}")
                print('=' * 46)
                summary = run_single_evaluation(args, eval_config)
                print(f"[saved] {summary_path}")
        results.append((eval_config["name"], summary_path, summary))

    if args.class_all:
        write_aggregate_summary(args.output_path, results)
