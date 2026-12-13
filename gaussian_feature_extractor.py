import torch
import torch.nn.functional as F
from tqdm import tqdm
from gaussian_renderer import render, GaussianModel


def extract_gaussian_features(dataset, views, gaussians : GaussianModel, pipeline, background, feature_level, lang_mode, prune_mode, is_save, feature_dim, lifting):
    """One pass over the views: prune bookkeeping in every mode, plus language-feature lifting.

    lifting:
      "center"   (fast)     each Gaussian takes the feature of the segment under its 2D position,
                            weighted by its significance there (Occam's LGS style).
      "full"   (std)       each Gaussian takes sum_p alpha*T(p) * f(p) over every pixel it covers
                            (LUDVIG / Dr.Splat style). Pixels of one segment share f, so this is
                            sum_k W[g, k] * f_k, where W[g, k] is Gaussian g's alpha*T summed over
                            segment k. W is the gradient of a K-channel render (one channel per
                            segment, colors = 0) seeded with the segment masks.
    """
    feature_dir = f"{dataset.source_path}/language_features" + (f"_{lang_mode}" if lang_mode != "" else "")
    zero_rgb = torch.zeros_like(gaussians.get_xyz)  # only the render info is used: skip SH colors

    for view in tqdm(views, desc="Rendering progress"):
        seg, table = view.get_seg_and_table(feature_dir, dataset.resolution, feature_level)
        seg = seg[0]

        seg_ids = torch.unique(seg[seg != -1]) if lifting == "full" else None
        if seg_ids is not None and seg_ids.numel() > 0:
            seg_masks = (seg[..., None] == seg_ids).permute(2, 0, 1).float()  # [K, H, W]
            with torch.enable_grad():
                colors = torch.zeros(zero_rgb.shape[0], seg_ids.numel(), device="cuda", requires_grad=True)
                render_pkg = render(view, gaussians, pipeline, background, override_color=colors)
                seg_weights, = torch.autograd.grad(render_pkg["render"], colors, grad_outputs=seg_masks)
        else:
            render_pkg = render(view, gaussians, pipeline, background, override_color=zero_rgb)

        if prune_mode:
            act = render_pkg["info"]["activated"]
            sig = render_pkg["info"]["significance"]
            pos2D = render_pkg["info"]["means2d"]
        else:
            act = render_pkg["info"]["activated_max"]
            sig = render_pkg["info"]["significance_max"]
            pos2D = render_pkg["info"]["max2d"]

        gaussians.accumulate_gaussian_feature_per_view(seg, table, act[0] > 0, sig[0], pos2D[0], lifting == "center", feature_dim)
        if seg_ids is not None and seg_ids.numel() > 0:
            gaussians.accumulate_full_feature(seg_weights, F.normalize(table[seg_ids], dim=-1))
