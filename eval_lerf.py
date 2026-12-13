#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import json
import os
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import cv2
from PIL import Image

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene import Scene
from utils.general_utils import safe_state


VIEW_LIST = {
    "figurines": ["frame_00041", "frame_00105", "frame_00152", "frame_00195"],
    "ramen": ["frame_00006", "frame_00024", "frame_00060", "frame_00065", "frame_00081", "frame_00119", "frame_00128"],
    "teatime": ["frame_00002", "frame_00025", "frame_00043", "frame_00107", "frame_00129", "frame_00140"],
    "waldo_kitchen": ["frame_00053", "frame_00066", "frame_00089", "frame_00140", "frame_00154"],
}

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TEXT_FEATURE_PATH = os.path.join(PROJECT_ROOT, "assets", "text_features.json")
RESULT_DIR_NAME = "eval_iou"


def save_rgba_png(rgb_3hw: torch.Tensor,
                  mask_hw: torch.Tensor,
                  path: str,
                  invert_alpha: bool = False):
    rgb = rgb_3hw.detach().to("cpu")
    mask = mask_hw.detach().to("cpu")

    if rgb.dtype.is_floating_point:
        rgb = (rgb.clamp(0, 1) * 255.0).round().to(torch.uint8)
    else:
        rgb = rgb.to(torch.uint8)
    rgb_hwc = rgb.permute(1, 2, 0).contiguous()

    if mask.dtype == torch.bool:
        alpha = mask.to(torch.uint8) * 255
    else:
        if mask.dtype.is_floating_point:
            alpha = (mask.clamp(0, 1) * 255.0).round().to(torch.uint8)
        else:
            maxv = int(mask.max().item()) if mask.numel() > 0 else 1
            alpha = (mask > 0).to(torch.uint8) * 255 if maxv <= 1 else mask.clamp(0, 255).to(torch.uint8)

    if invert_alpha:
        alpha = 255 - alpha

    rgba = torch.cat([rgb_hwc, alpha.unsqueeze(-1)], dim=-1)
    Image.fromarray(rgba.numpy(), mode="RGBA").save(path)


def load_images_and_filenames(gt_images_path):
    filenames = [f for f in os.listdir(gt_images_path) if f.endswith(".jpg")]
    images = []
    file_names_without_extensions = []
    for filename in filenames:
        image_path = os.path.join(gt_images_path, filename)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        image[image > 128] = 255
        image[image <= 128] = 0
        if image is not None:
            images.append(image)
        file_names_without_extensions.append(os.path.splitext(filename)[0])

    return file_names_without_extensions, images


def get_rel_thr_point_mask(text_feat, cluster_feats, cluster_labels, thr, text_name):
    max_idx = (0, 0)
    max_sim = -1
    min_sim = 1
    point_mask = torch.zeros_like(cluster_labels[0], dtype=torch.bool)

    for lvl, feats in enumerate(cluster_feats):
        for label, feat in feats.items():
            sim = text_feat @ feat.T
            if max_sim < sim:
                max_sim = sim
                max_idx = (lvl, label)
            if min_sim > sim:
                min_sim = sim

    denom = max_sim - min_sim
    for lvl, feats in enumerate(cluster_feats):
        for label, feat in feats.items():
            sim = text_feat @ feat.T
            if denom > 0 and ((sim - min_sim) / denom) > thr:
                point_mask |= (cluster_labels[lvl] == label)

    return max_idx, point_mask


def calculate_iou(pred, gt):
    intersection = torch.sum((pred > 0) & (gt > 0))
    union = torch.sum((pred > 0) | (gt > 0))
    iou = intersection / union if union > 0 else 0
    return iou


def build_scene_parser():
    parser = ArgumentParser(description="Per-scene evaluation parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser, model, pipeline


def build_scene_cmdline(scene_name, args):
    cmdline = [
        "-m", os.path.join(args.model_root, scene_name),
        "-o", os.path.join(args.output_root, scene_name),
        "--iteration", str(args.iteration),
    ]

    if args.source_root:
        cmdline.extend(["-s", os.path.join(args.source_root, scene_name)])
    if args.feature_level is not None:
        cmdline.extend(["--feature_level", str(args.feature_level)])
    if args.white_background:
        cmdline.append("--white_background")
    if args.skip_train:
        cmdline.append("--skip_train")
    if args.skip_test:
        cmdline.append("--skip_test")
    if args.quiet:
        cmdline.append("--quiet")

    return cmdline


def format_scene_result(result):
    return (
        f"scene_name: {result['scene_name']}\n"
        f"mious: {result['miou']:.1f}, m50: {result['m50']:.1f} m25: {result['m25']:.1f}\n"
    )


def write_scene_result(scene_output_path, result):
    result_dir = os.path.join(scene_output_path, RESULT_DIR_NAME)
    os.makedirs(result_dir, exist_ok=True)
    result_path = os.path.join(result_dir, "eval_result.txt")
    with open(result_path, "w") as f:
        f.write(format_scene_result(result))


def build_summary_lines(results):
    lines = ["============== Overall Summary =============="]
    summary = {}
    for key in ["miou", "m50", "m25"]:
        values = np.array([result[key] for result in results], dtype=np.float64)
        summary[key] = float(values.mean())
        lines.append(f"{key}: {summary[key]:.1f}")
    lines.append("=============================================")
    return lines, summary


def write_overall_summary(output_root, results):
    summary_path = os.path.join(output_root, "eval_summary.txt")
    lines = []
    for result in results:
        lines.append(format_scene_result(result).rstrip())
        lines.append("")

    summary_lines, _ = build_summary_lines(results)
    lines.extend(summary_lines)
    lines.append("")

    with open(summary_path, "w") as f:
        f.write("\n".join(lines))


def render_set_for_scene(scene_name, dataset, iteration, views, gaussians, background, args):
    render_root = os.path.join(dataset.output_path, RESULT_DIR_NAME)
    gto_path = os.path.join(render_root, "part", "gt")
    gtr_path = os.path.join(render_root, "part", "gt_render")
    pred_path = os.path.join(render_root, "part", "pred_render")

    for path in [ gto_path, gtr_path, pred_path]:
        os.makedirs(path, exist_ok=True)

    feature_level = getattr(dataset, "feature_level", 3)
    prun_path = os.path.join(dataset.output_path, f"chkpnt{iteration}_prunmask_{feature_level}.pth")
    langfeat_path = os.path.join(dataset.output_path, f"chkpnt{iteration}_clusterfeat_{feature_level}.pth")
    label_path = os.path.join(dataset.output_path, f"chkpnt{iteration}_clusterlabel_{feature_level}.pth")

    prun_mask = torch.load(prun_path, weights_only=True)
    cluster_feats = torch.load(langfeat_path, weights_only=True)
    cluster_labels = torch.load(label_path, weights_only=True)

    gaussians.prune_points(prun_mask)

    with open(args.text_feature_path, "r") as f:
        data_loaded = json.load(f)

    all_texts = list(data_loaded.keys())
    text_features = torch.from_numpy(np.array(list(data_loaded.values()))).to(torch.float32)

    if scene_name not in VIEW_LIST:
        raise ValueError(f"Unknown scene_name '{scene_name}'. Available: {sorted(VIEW_LIST)}")

    gt_path = os.path.join(args.label_mask_root, scene_name)
    frame_names = VIEW_LIST[scene_name]
    ious = []
    black_back = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    for frame in frame_names:
        gt_images_path = os.path.join(gt_path, frame)
        file_names, images = load_images_and_filenames(gt_images_path)
        target_text = file_names

        query_text_feats = torch.zeros(len(target_text), 512, device="cuda")
        for i, text in enumerate(target_text):
            feat = text_features[all_texts.index(text)].unsqueeze(0)
            query_text_feats[i] = feat

        for t_i, text_feat in enumerate(query_text_feats):
            text_feat = F.normalize(text_feat.unsqueeze(0), dim=1, p=2)
            max_idx, point_mask = get_rel_thr_point_mask(
                text_feat, cluster_feats, cluster_labels, args.text_threshold, target_text[t_i]
            )
            gt_image = torch.from_numpy(np.array(images[t_i])).cuda()
            gt_mask = gt_image > 0

            for view in views:
                if view.image_name[:-4] != frame:
                    continue

                render_pkg = render(view, gaussians, None, background, point_mask)
                render_image = render_pkg["render"]
                alphas = render_pkg["render_alphas"][0].squeeze(-1)
                alpha_mask = alphas > args.alpha_threshold

                save_rgba_png(view.original_image, gt_mask, f"{gtr_path}/{view.image_name}_{target_text[t_i]}.png")
                save_rgba_png(render_image, torch.ones_like(gt_mask), f"{pred_path}/{view.image_name}_{target_text[t_i]}.png")

                #override_color = torch.zeros_like(gaussians.get_xyz)
                #override_color[point_mask] = 1
                #override_color[~point_mask] = 0
                
                #render_pkg= render(view, gaussians, None, bg_color=black_back,override_color=override_color)
                #mask_image = render_pkg["render"][0]

                #occul_mask = mask_image > 0.01

                valid_mask = alpha_mask #& occul_mask
                iou = calculate_iou(valid_mask, gt_image)
                ious.append(iou.item())

                if t_i == 0:
                    torchvision.utils.save_image(view.original_image, f"{gto_path}/{view.image_name}.png")

    ious = np.array(ious)
    m50 = float(np.sum(ious > 0.5) / ious.shape[0])
    m25 = float(np.sum(ious > 0.25) / ious.shape[0])
    miou = float(np.mean(ious * 100))

    print("==============================================")
    print(f"scene_name: {scene_name}")
    print(f"mious: {miou:.1f}, m50: {m50 * 100:.1f} m25: {m25 * 100:.1f}")
    print("==============================================")

    return {
        "scene_name": scene_name,
        "miou": miou,
        "m50": m50 * 100.0,
        "m25": m25 * 100.0,
    }


def render_sets_for_scene(scene_name, dataset, iteration, background, args):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        dataset.depths = ""
        dataset.train_test_exp = False
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        return render_set_for_scene(
            scene_name,
            dataset,
            scene.loaded_iter,
            scene.getTrainCameras(),
            gaussians,
            background,
            args,
        )


def evaluate_scene(scene_name, args):
    scene_parser, scene_model, _ = build_scene_parser()
    scene_args = get_combined_args(scene_parser, build_scene_cmdline(scene_name, args))
    dataset = scene_model.extract(scene_args)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    result = render_sets_for_scene(
        scene_name, dataset, scene_args.iteration, background, args
    )
    write_scene_result(dataset.output_path, result)
    return result


def print_summary(results):
    if not results:
        return

    summary_lines, _ = build_summary_lines(results)
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    parser = ArgumentParser(description="Multi-scene IoU evaluation for LeRF")
    parser.add_argument("--model_root", required=True, type=str)
    parser.add_argument("--source_root", required=True, type=str)
    parser.add_argument("--output_root", required=True, type=str)
    parser.add_argument("--label_mask_root", required=True, type=str)
    parser.add_argument("--text_feature_path", default=DEFAULT_TEXT_FEATURE_PATH, type=str)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--feature_level", default=None, type=int)
    parser.add_argument("--white_background", action="store_true")
    parser.add_argument("--text_threshold", default=0.9, type=float)
    parser.add_argument("--alpha_threshold", default=0.7, type=float)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)

    results = []
    for scene_name in args.scenes:
        print(f"Evaluating {scene_name}...")
        results.append(evaluate_scene(scene_name, args))

    print_summary(results)
    write_overall_summary(args.output_root, results)
