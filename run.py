import torch
from scene import Scene
import os
import time
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
# from torch_cluster import fps
import cudf
import cugraph
import cuml

import colorsys
import tree_dbscan as td
import gaussian_feature_extractor
from torchvision.utils import save_image


from render import render_hier
from utils.cuda_profiler import cuda_block


def draw_edge_in_scene(scene ,gaussians:GaussianModel, edge_index, weight, k):
    #test
    print("draw edge...")
    row, col = edge_index

    color = gaussians.get_features_dc
    edge_mask = weight < 0
    print("non-positive edge: {}".format(edge_mask.sum()))
    
    edge_color = (torch.tensor([1., 0., 0.], device="cuda") - 0.5) /  0.282095
    color[row[edge_mask],0] = edge_color
    color[col[edge_mask],0] = edge_color

    rest = gaussians.get_features_rest
    rest[row[edge_mask],:] = 0
    rest[col[edge_mask],:] = 0
    
    scene.save(k)
    print("done.")


#import kornia.color as kc

def generate_vivid_colors(n_clusters, is_sh=True):
    colors = []
    torch.seed()
    for i in range(n_clusters):
        h =  torch.rand(1).item()  # Hue ∈ [0, 1)
        #h = i / n_clusters
        s = 0.7 + 0.3 * torch.rand(1).item()  # Saturation ∈ [0.9, 1.0]
        v = 0.7 + 0.3 * torch.rand(1).item()  # Value ∈ [0.9, 1.0]
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append([r, g, b])

    colors = torch.tensor(colors, dtype=torch.float32, device="cuda")  # [n_clusters,3]  
    
    if is_sh:                                 # [n_clusters,3]
        return (colors - 0.5) / 0.282095
    else:
        return colors

def generate_pastel_colors(n_clusters, is_sh=True):
    colors = []
    for i in range(n_clusters):
        h = torch.rand(1).item()                 # Hue ∈ [0,1)
        s = 0.2 + 0.25 * torch.rand(1).item()    # Low saturation: 0.2-0.45
        v = 0.85 + 0.15 * torch.rand(1).item()   # High value: 0.85-1.0
        
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append([r, g, b])

    colors = torch.tensor(colors, dtype=torch.float32, device="cuda")  # [n_clusters,3]

    if is_sh:
        return (colors - 0.5) / 0.282095
    else:
        return colors

def draw_clusters_in_scene(scene : Scene,
                           gaussians: GaussianModel,
                           labels: torch.Tensor,
                           k: int, is_save):
    """
    scene:       Scene to update
    gaussians:   Gaussian model
    labels:      torch.Tensor, shape [N], dtype=int32, device=cuda
    k:           Save iteration
    """

    device = labels.device
    N      = labels.shape[0]
    # Vertex indices
    vertex = torch.arange(N, dtype=torch.int64, device=device)
    # Cluster assignments
    partition = labels  # int32 CUDA tensor

    # Number of clusters, excluding noise label -1
    max_lbl    = int(partition.max().item())
    n_clusters = max_lbl + 1 if max_lbl >= 0 else 0
    print(f"n_clusters: {n_clusters}")
    if n_clusters == 0:
        return
    # Generate cluster colors.
    color_tensor    = generate_vivid_colors(n_clusters).to(device)  # [n_clusters, 3]
    #color_tensor    = generate_pastel_colors(n_clusters).to(device) 
    gaussian_colors = color_tensor[partition.clamp(min=0)]         # [N,3]

    noise_mask = (partition == -1)
    if noise_mask.any():
        gaussian_colors[noise_mask] = - 0.5 /  0.282095

    # Update scene colors.
    color = gaussians.get_features_dc    # [N, 1, 3] tensor
    color[vertex, 0, :] = gaussian_colors
    rest = gaussians.get_features_rest
    rest[:] = 0

    # gaussians.prune_points(noise_mask)
    # scene.save(k+1)
    
    if is_save:
        scene.save(k+1)

import torch
 

def create_edges(gaussians:GaussianModel,k,ratio,is_align):
    
    if hasattr(gaussians,"_semantic_feature"):
        print("use dino_feat")
        semantic_feature = gaussians._semantic_feature.detach()
    elif hasattr(gaussians,"_language_feature"):
        print("use clip_feat")
        semantic_feature = gaussians.get_language_feature.detach()
        
    points = gaussians.get_xyz.detach()

    if is_align:
        knn = cuml.NearestNeighbors(n_neighbors=k, algorithm='brute')
        knn.fit(points)
        w1, _ = knn.kneighbors(points)

        knn.fit(semantic_feature)
        w2, _ = knn.kneighbors(semantic_feature)

        pos_ratio = float(w2.mean() / w1.mean()) * ratio
        print(f"pos_ratio: {pos_ratio}")

    else:
        pos_ratio = ratio

    feats = torch.cat([semantic_feature, pos_ratio * points], dim=1)

    knn = cuml.NearestNeighbors(n_neighbors=k, algorithm='brute')
    knn.fit(feats)
    _, idx = knn.kneighbors(feats)
    idx =  torch.as_tensor(idx)

    N = idx.shape[0]
    row = torch.arange(N, device=idx.device, dtype=torch.int32).unsqueeze(1).repeat(1, k).reshape(-1)
    col = idx.reshape(-1).to(torch.int32)
    edge_index = torch.stack([row, col], dim=0)
    edge_index = torch.unique(edge_index, dim=1)

    print(edge_index.shape)

    return edge_index


def create_gaussian_graph(gaussians : GaussianModel, k, pos_rate, is_align, ignore_weight):
    print("create edge indices (k={})".format(k))
    
    #Digraph Edge Construction
    with cuda_block("Digraph Edge Construction"):
        edge_index = create_edges(gaussians,k,pos_rate,is_align)
    
    #Edge Weight Formulation
    with cuda_block("Edge Weight Formulation"):
        seg_feature = gaussians.get_seg_feature
        row, col = edge_index

        num_edges = row.size(0)
        batch_size = 1000000
        eps = 1e-16

        weight = torch.full((num_edges,), 0,  dtype=torch.float32, device="cuda")
        valid_mask = torch.empty(num_edges, dtype=torch.bool ,device="cuda")

        pbar = tqdm(total=num_edges, desc="Weight calculation", leave=True)

        for start in range(0, num_edges, batch_size):
            
            #compute seg_weight
            end = min(start + batch_size, num_edges)
            r = row[start:end]
            c = col[start:end]
            
            x_row = seg_feature[r].permute(2,0,1)
            x_col = seg_feature[c].permute(2,0,1)

            nonnoise_mask = ((x_row[0] != -1) | (x_col[0] != -1) ).to(torch.int8)
            match = ((x_row[0] == x_col[0])).to(torch.int8)   # bool→int8
            valid = ((x_row[0] >= -1) & (x_col[0] >= -1) & nonnoise_mask).to(torch.int8)

            sig = x_row[1] * x_col[1] * valid
            sig = sig / (sig.sum(dim=1,keepdim = True) + eps)

            valid_sum = valid.sum(dim=1,keepdim = True)
            valid_mask[start:end] = valid_sum.squeeze(1) != 0

            if ignore_weight:
                weight[start:end] = ((match*valid).to(torch.float32)).sum(dim=1) / valid.sum(dim=1) #0~1

            else:
                weight[start:end] = ((match  * valid ).to(torch.float32) * sig).sum(dim=1) #0~1
            
            pbar.update(end - start)

        pbar.close()
        
        #edge pruning
        print("pruned {} / {} edges".format((~valid_mask).sum(),valid_mask.size(0)))
        edge_index = edge_index[:,valid_mask]
        weight = weight[valid_mask]

    print(weight.mean(),weight.max(),weight.min(),weight.std())

    return edge_index, weight


def gaussian_graph_clustering(gaussians : GaussianModel, scene, k, min_samples, is_directed,args):
    
    edge_index, weight = create_gaussian_graph(
        gaussians, k, args.pos_rate, args.is_align, args.ignore_weight
    )

    #TreeDBSCAN
    with cuda_block("TreeDBSCAN"):
        N = gaussians.get_xyz.shape[0]
        if args.is_tree:
            labels, _ = td.dbscan_hier2(edge_index,weight, min_samples, N, is_directed,args)
        else:
            labels, _ = td.dbscan_hier(edge_index,weight, min_samples, N, is_directed,args)
    return labels

def extract_lang_features(model_path, iteration, dataset, views, gaussians: GaussianModel,
                          pipeline, background, feature_level, lang_mode, prune_mode,
                          is_save, feature_dim, lifting, pca_dim):
    
    with cuda_block("extract_lang_features"):
        gaussian_feature_extractor.extract_gaussian_features(dataset, views, gaussians, pipeline, background, feature_level, lang_mode, prune_mode, is_save, feature_dim, lifting)

    lang_save_path = os.path.join(model_path, f'chkpnt{iteration}_langfeat_{feature_level}.pth')
    prun_save_path = os.path.join(model_path, f'chkpnt{iteration}_prunmask_{feature_level}.pth')
    
    with cuda_block("finalize_lang_features"):
        gaussians.finalize_gaussian_features(
            lang_save_path, prun_save_path,
            is_save, pca_dim
        )
    
def extract_seg_features(model_path, iteration, dataset, views, gaussians : GaussianModel, pipeline, background, feature_level, lang_mode, is_save, seg_mode):

    N = len(views)
    zero_rgb = torch.zeros_like(gaussians.get_xyz)  # only the render info is used: skip SH colors
    for i, view in enumerate(tqdm(views, desc="Rendering progress")):
        render_pkg= render(view, gaussians, pipeline, background, override_color=zero_rgb)
        
        if lang_mode != "":
            gt_seg, _ = view.get_seg_feature(mask_feature_dir=f"{dataset.source_path}/language_features_{lang_mode}", resolution = dataset.resolution, feature_level=feature_level)
        else:
            gt_seg, _ = view.get_seg_feature(mask_feature_dir=f"{dataset.source_path}/language_features", resolution = dataset.resolution, feature_level=feature_level)

        act = render_pkg["info"]["activated"] # torch.Size([1, 1682106])
        sig = render_pkg["info"]["significance"] # torch.Size([1, 1682106])
        means2D = render_pkg["info"]["means2d"] #torch.Size([1, 1682106, 2])
        
        max2D = render_pkg["info"]["max2d"]
        act_max = render_pkg["info"]["activated_max"]
        sig_max = render_pkg["info"]["significance_max"]

        mask_mean = (act[0] > 0)
        mask_max = (act_max[0] > 0)
        
        gaussians.accumulate_seg_feature_for_gaussian(gt_seg.squeeze(0), mask_mean, mask_max, means2D[0], max2D[0], sig[0], sig_max[0], N, i,seg_mode)
    
    # Filtering
    seg_save_path = os.path.join(model_path, f'chkpnt{iteration}_segfeat_{feature_level}.pth')
    gaussians.finalize_gaussian_features_2(seg_save_path)


def process_scene_seg_features(dataset : ModelParams, iteration : int, pipeline : PipelineParams, args):
    
    with torch.no_grad():

        #default warmup
        G = cugraph.Graph()
        G.from_cudf_edgelist(
            cudf.DataFrame({"src": [0], "dst": [1]}),
            source="src",
            destination="dst"
        )

        with cuda_block("gaussian setting"):
            gaussians = GaussianModel(dataset.sh_degree)
            dataset.depths = ''
            dataset.train_test_exp = False
            dataset.data_device = "cpu"  # camera images are not used here; keep them off the GPU
            scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, include_feature=True)

            bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
            background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
            cameras = scene.getTrainCameras()
            #feats_path = os.path.join(args.model_path,"features_512.npy")
            #gaussians.alloc_language_features(feats_path,6)

            lang_mode = args.langmode
            prune_mode = args.prune_mode
            is_save = False
            lifting = args.lifting

            print(f"{'std' if lifting == 'full' else 'fast'} mode ({lifting} lifting)")

            feature_dim = 512
    
            print(f"total points : {gaussians.get_xyz.shape[0]}")
            print(f"total views : {len(cameras)}")

        #feature lifting
        with cuda_block("feature lifting"):
            extract_lang_features(
                args.output_path, iteration, dataset, cameras,
                gaussians, pipeline, background, args.feature_level,
                lang_mode, prune_mode, is_save, feature_dim,
                lifting, args.pca_dim
            )

        # generate mask & weight vector
        with cuda_block("generate mask & weight vector"):
            extract_seg_features(
                args.output_path, iteration, dataset, cameras,
                gaussians, pipeline, background, args.feature_level,
                lang_mode ,is_save,args.seg_mode)
        
        
        k= args.knn; min_samples = k; is_directed = args.is_directed
        labels = gaussian_graph_clustering(gaussians, scene, k, min_samples, is_directed,args)

        save_output(iteration,args.feature_level,labels,scene,is_save)

        if args.visual_level:
            scene_name = args.output_path.split('/')[-1]
            for i, labs in enumerate(labels):
                for j in range(10):
                    draw_clusters_in_scene(scene,gaussians,labs,k,is_save)
                    render_hier(
                        dataset.output_path, "train", k+1, cameras,
                        gaussians, pipeline, background,
                        dataset.train_test_exp, True, scene_name ,i, j)
    
        #Semantic Refinement
        with cuda_block("Semantic Refinement"):
            if args.visual_matching:
                extract_cluster_feature(
                    gaussians, cameras, background, dataset,
                    args.output_path, iteration, lang_mode,
                    0.7, True, args.feature_level)
            else:
                extract_cluster_feature(
                    gaussians, cameras, background, dataset,
                    args.output_path, iteration, lang_mode,
                    0.7, False, args.feature_level)

def match_clusters_to_masks(cluster_ids_2d, gt_seg, cluster_ids, gaussian_labels, n_clusters, label_lo, label_hi, iou_thr):
    """Which visible clusters match a SAM mask of this view, for all clusters at once.

    A cluster's SAM label is the most frequent label among its Gaussians in this view
    (label -2 counts once; ties go to the smallest label). The cluster matches when that
    label is a mask (>= 0) and the cluster's rendered region overlaps the mask with IoU > iou_thr.
    cluster_ids, gaussian_labels: cluster and SAM label of every non-noise Gaussian.
    Returns matched [C] bool, the SAM label [C] and the SAM mask area [C] of every cluster.
    """
    n_labels = label_hi - label_lo + 1
    counts = torch.bincount(cluster_ids * n_labels + (gaussian_labels - label_lo),
                            minlength=n_clusters * n_labels).view(n_clusters, n_labels)
    if label_lo <= -2:
        counts[:, -2 - label_lo].clamp_(max=1)
    sam_label = counts.argmax(dim=1) + label_lo

    rendered = cluster_ids_2d >= 0
    render_area = torch.bincount(cluster_ids_2d[rendered], minlength=n_clusters)
    label_of_pixel = sam_label[cluster_ids_2d.clamp(min=0)]
    inter = torch.bincount(cluster_ids_2d[rendered & (gt_seg == label_of_pixel)], minlength=n_clusters)
    mask_area = torch.bincount(gt_seg[gt_seg >= 0], minlength=max(label_hi + 1, 0))
    sam_area = mask_area[sam_label.clamp(min=0)]
    iou = inter / (render_area + sam_area - inter)
    matched = (render_area > 0) & (sam_label >= 0) & (iou > iou_thr)
    return matched, sam_label, sam_area


def extract_cluster_feature(gaussians, views, background, dataset, model_path, iteration, lang_mode ,iou_thr, save_associate_image = False, feature_level = 3):
    
    feature_dim = 512
    
    seg_feats = gaussians.get_seg_feature
    labels = torch.load(f"{model_path}/chkpnt{iteration}_clusterlabel_{feature_level}.pth",weights_only=True)

    if lang_mode != "":
        lang_feat_dir=f"{dataset.source_path}/language_features_{lang_mode}"
    else:
        lang_feat_dir=f"{dataset.source_path}/language_features"
    
    opacs = gaussians.get_opacity
    # Only max_id_per_pixels is used: render zero colors and skip the SH evaluation.
    zero_rgb = None if save_associate_image else torch.zeros_like(gaussians.get_xyz)
    label_lo, label_hi = int(seg_feats[..., 0].min()), int(seg_feats[..., 0].max())

    L = labels.shape[0]
    cluster_feats_list = []

    for lvl in range(L):
        cluster_labels = labels[lvl]
        valid_mask = cluster_labels != -1
        cluster_features = {}
        point_features = torch.zeros((cluster_labels.shape[0],feature_dim),device='cuda')
        point_weights = torch.zeros((cluster_labels.shape[0],1),device='cuda')

        valid_idx = valid_mask.nonzero().squeeze(1)
        cluster_ids = cluster_labels[valid_mask].long()
        n_clusters = int(cluster_labels.max()) + 1

        for i, view in enumerate(tqdm(views,desc=f"lvl {lvl}")):
            if n_clusters <= 0:
                break
            
            view_label = seg_feats[:,i,0]
            weights = seg_feats[:,i,1]
            gt_seg, lang_feats = view.get_seg_and_table(lang_feat_dir, dataset.resolution, feature_level)
            gt_seg = gt_seg[0]

            render_pkg= render(view, gaussians, None, background,valid_mask, override_color=zero_rgb)
            max_ids_2d = render_pkg["info"]["max_id_per_pixels"][0]

            nonnoise_mask = max_ids_2d != -1

            cluster_ids_2d = torch.full_like(max_ids_2d,-1)
            cluster_ids_2d[nonnoise_mask] = cluster_labels[valid_mask][max_ids_2d[nonnoise_mask]]
            cluster_ids_2d = cluster_ids_2d.long()

            gaussian_labels = view_label[valid_mask].long()
            matched, sam_label, sam_area = match_clusters_to_masks(
                cluster_ids_2d, gt_seg, cluster_ids, gaussian_labels, n_clusters, label_lo, label_hi, iou_thr)

            # Gaussians of matched clusters that carry the cluster's SAM label, grouped by cluster
            # (ascending index inside each cluster, as boolean-mask indexing gives them).
            hit = matched[cluster_ids] & (gaussian_labels == sam_label[cluster_ids])
            hit_cluster = cluster_ids[hit]
            order = torch.sort(hit_cluster, stable=True).indices
            rows = valid_idx[hit][order]
            sizes = torch.bincount(hit_cluster, minlength=n_clusters).tolist()

            start = 0
            for id, size in enumerate(sizes):
                if size == 0:
                    continue
                mask = rows[start:start + size]
                start += size

                # Same arithmetic as the per-cluster loop: sum the weights in index order, then add.
                mask_weight = weights[mask].sum()
                coef = sam_area[id] * mask_weight
                point_features.index_add_(0, mask, (coef * lang_feats[sam_label[id]]).expand(size, -1))
                point_weights.index_add_(0, mask, coef.expand(size, 1))

                if save_associate_image:
                    render_mask = cluster_ids_2d == id
                    sam_mask = gt_seg == sam_label[id]
                    iou = (render_mask & sam_mask).sum() / (render_mask | sam_mask).sum()
                    save_path = os.path.join(model_path,'train', 'ours_11', f'mask_selection_iou_{lvl}', f'cluster_{id}')
                    makedirs(save_path, exist_ok=True)
                    image = render_pkg["render"]
                    image = image * render_mask
                    bin_mask = sam_mask.float().repeat(3, 1, 1)
                    batch = torch.stack([image, bin_mask], 0)    # [2,3,H,W]
                    save_image(batch, f"{save_path}/view_{view.image_name}_{format(float(iou), '.2f')}.png", nrow=2, padding=10)
        
        point_features = point_features / (point_weights + 1e-16)
        for label in cluster_labels.unique():
            cluster_mask = cluster_labels==label
            zero_mask = (point_features[cluster_mask] == 0).all(dim=1)
            if zero_mask.sum() / zero_mask.shape[0] > 0.5:
              continue
            # if opacs[cluster_mask][zero_mask].sum() / opacs[cluster_mask].sum() > 0.9:
            #     continue
            cluster_feature = (point_features[cluster_mask]*opacs[cluster_mask]).sum(dim=0) / opacs[cluster_mask].sum()
            #cluster_feature = (point_features[cluster_mask]).mean(dim=0)
            cluster_features[label] = torch.nn.functional.normalize(cluster_feature,dim=0)

        cluster_feats_list.append(cluster_features)
    
    valid_cluster_nums = [len(feats) for feats in cluster_feats_list]
    print(f"valid cluster nums {sum(valid_cluster_nums)}")
    cluster_save_path = os.path.join(model_path, f'chkpnt{iteration}_clusterfeat_{feature_level}.pth')
    torch.save(cluster_feats_list,cluster_save_path)
    
def save_output(iteration,feature_level,total_labels,scene,is_save):
    if is_save:
        start = time.perf_counter()
        scene.save(10)
        end = time.perf_counter()
        print(f"save ply time : {end-start}")
    
    label_save_path = os.path.join(args.output_path, f'chkpnt{iteration}_clusterlabel_{feature_level}.pth')
    torch.save(total_labels,label_save_path) # (N,level_num)


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    # Defaults match scripts/run_lerf.sh and scripts/run_scannet.sh in std mode.
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--langmode",type=str,default='')
    parser.add_argument("--lifting", choices=("center", "full"), default="full",
                        help="center: fast mode (Occam's LGS style); full: std mode, every covered pixel (LUDVIG / Dr.Splat style)")
    tree_group = parser.add_mutually_exclusive_group()
    tree_group.add_argument("--is_tree", dest="is_tree", action="store_true", help="hierarchical TreeDBSCAN (default)")
    tree_group.add_argument("--no_tree", dest="is_tree", action="store_false", help="cluster each level independently")
    parser.add_argument("--start",type=float,default=0.6)
    parser.add_argument("--end",type=float,default=0.99)
    parser.add_argument("--knn",type=int,default=10)
    parser.add_argument("--n_lvl",type=int,default=10)
    parser.add_argument("--noise_thr",type=int,default=50)
    parser.add_argument("--erosion_thr",type=float,default=0.5)
    parser.add_argument("--pos_rate",type=float,default=1.5)
    parser.add_argument("--space_mode", choices=("lin", "exp"), default="lin")
    parser.add_argument("--seg_mode",type=int,default=0)
    parser.add_argument("--prune_mode",type=int,default=0)
    parser.add_argument("--pca_dim", type=int, default=6)

    parser.add_argument("--is_align", type=int, default=1)
    parser.add_argument("--ignore_weight", type=int, default=0)
    parser.add_argument("--is_directed", type=int, default=1)
    parser.add_argument("--visual_level",action="store_true")
    parser.add_argument("--visual_matching",action="store_true")


    parser.set_defaults(is_tree=True, feature_level=3)
    args = get_combined_args(parser)
    
    safe_state(args.quiet)

    start = time.perf_counter()

    process_scene_seg_features(model.extract(args), args.iteration, pipeline.extract(args), args)

    #torch.cuda.synchronize()
    print("-----------------------------------------------------------")
    print(f"[ Total running time ] : {int(time.perf_counter()-start)}")
    print("-----------------------------------------------------------")
