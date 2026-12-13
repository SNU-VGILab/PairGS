import torch
import cudf
import cupy as cp
import cugraph
from torch.utils.dlpack import from_dlpack
from tqdm import tqdm
import numpy as np

def get_core_graph(df_thr:cudf.DataFrame,min_samples,dir):

    G_thr = cugraph.Graph(directed = True)
    G_thr.from_cudf_edgelist(df_thr, source="src", destination="dst")
    
    if dir:
        deg_df  = G_thr.out_degree()   # ['vertex','degree']
    else:
        deg_df  = G_thr.degree()

    #print(deg_df["degree"].describe())
    core_df = deg_df[deg_df["degree"] >= min_samples]

    vert_core = core_df["vertex"]

    # Build the core subgraph.
    # Use isin for a simple membership filter.
    mask_src = df_thr["src"].isin(vert_core)
    mask_dst = df_thr["dst"].isin(vert_core)
    df_core  = df_thr[mask_src & mask_dst]

    G_core = cugraph.Graph(directed=False)
    G_core.from_cudf_edgelist(df_core, source="src", destination="dst")

    return G_core

def dbscan_hier(edge_index: torch.Tensor,
                          weight: torch.Tensor,
                          min_samples: int, N, is_directed : bool, args) -> torch.Tensor:
    
    print("run dbscan clustering (hierarchy version)")

    # 1) PyTorch → CuPy (zero-copy via CUDA Array Interface)
    row, col = edge_index

    # Build the cuDF edge table on GPU.
    df = cudf.DataFrame({
        "src": cudf.Series(row),
        "dst": cudf.Series(col),
        "weight": cudf.Series(weight)
    })

    # mean = weight.mean()
    # std = weight.std()
    # start = mean-std
    # end = 0.98 if  0.98 < mean+std else mean+std

    start = args.start
    end = args.end
    levels = args.n_lvl

    print(f"form {start} to {end}")

    labels_cp = cp.full((levels,N), -1, dtype=cp.int32)

    thr_list = torch.linspace(start, end, steps=levels)
    print(thr_list)
    df_thr = df
     
    next_cc = cudf.DataFrame({}) #initialize

    for lvl, thr in enumerate(tqdm(thr_list, desc="dbscan-hierarchy")):
        
        df_thr = df_thr[df_thr["weight"] >= thr]

        G_core = get_core_graph(df_thr,min_samples,is_directed)

        # Extract connected components.
        next_cc = cugraph.connected_components(G_core)
        next_cc = remove_tiny_cc(next_cc , args.noise_thr)
        cc_df = next_cc

        new_labels, _ = cc_df["labels"].factorize()

        # Assign component labels to core points.
        labels_cp[lvl][cc_df["vertex"]] = new_labels
        
        # border points labeling
        label_propagation(df_thr,labels_cp[lvl],1,thr,False)

    labels = from_dlpack(labels_cp.toDlpack())
    print("done")

    num_clusters = torch.tensor([torch.unique(col).numel() for col in labels],
                  device=labels.device)
    
    print(f"number of clusters per level :\n {num_clusters}")


    return labels, thr_list


def dbscan_hier2(edge_index: torch.Tensor,
                          weight: torch.Tensor,
                          min_samples: int, N, is_directed : bool, args) -> torch.Tensor:
    
    print("run dbscan clustering (hierarchy version)")

    # 1) PyTorch → CuPy (zero-copy via CUDA Array Interface)
    row, col = edge_index

    # Build the cuDF edge table on GPU.
    df = cudf.DataFrame({
        "src": cudf.Series(row),
        "dst": cudf.Series(col),
        "weight": cudf.Series(weight)
    })

    # mean = weight.mean()
    # std = weight.std()
    # start = mean-std
    # end = 0.98 if  0.98 < mean+std else mean+std

    start = args.start
    end = args.end
    levels = args.n_lvl

    print(f"form {start} to {end}")

    labels_cp = cp.full((levels,N), -1, dtype=cp.int32)

    if args.space_mode == "lin":
        thr_list = torch.linspace(start, end, steps=levels)
    elif args.space_mode == "exp":
        thr_list = np.log10(np.linspace(np.power(10,start),np.power(10,end), levels))
    df_thr = df
    print(thr_list)
    prev_cc = cudf.DataFrame({}) #initialize

    for lvl, thr in enumerate(tqdm(thr_list, desc="dbscan-hierarchy")):
        
        df_thr = df_thr[df_thr["weight"] >= thr]

        G_core = get_core_graph(df_thr,min_samples,is_directed)

        # Extract connected components.
        next_cc = cugraph.connected_components(G_core)
        next_cc = remove_tiny_cc(next_cc , args.noise_thr)
        updated_prev_cc, cc_df = update_tree(prev_cc, next_cc, args.erosion_thr)
        prev_cc = updated_prev_cc

        new_labels, _ = cc_df["labels"].factorize()

        # Assign component labels to core points.
        labels_cp[lvl][cc_df["vertex"]] = new_labels
        
        # border points labeling
        label_propagation(df_thr,labels_cp[lvl],1,thr,False)


    labels = from_dlpack(labels_cp.toDlpack())
    print("done")

    num_clusters = torch.tensor([torch.unique(col).numel() -1 for col in labels],
                  device=labels.device)
    
    #print(f"number of clusters per level :\n {num_clusters}")
    #print(f"{num_clusters} total num : {num_clusters.sum()}")

    return labels, num_clusters

def remove_tiny_cc(cc_df, k):

    comp_sizes = (
        cc_df['labels']
        .value_counts()                     # Count members for each label
        .rename('size')
        .reset_index()                      # columns = ['index','size']
        .rename(columns={'index':'labels'}) # Normalize the column name to 'labels'
    )
    # comp_sizes now stores the size of each label.

    # Find components smaller than k.
    small_labels = comp_sizes.query('size < @k')['labels']

    # Remove small components from cc_df.
    # Use isin for GPU-side filtering.

    mask_keep = ~cc_df['labels'].isin(small_labels)
    cc_df = cc_df[mask_keep]

    return cc_df

def update_tree(prev, next, erosion_thr=0.5):

    if len(prev) == 0:
        return next, next

    # Normalize label column names.
    prev_cc = prev.rename(columns={'labels': 'cc_prev'})
    next_cc = next.rename(columns={'labels': 'cc_next'})

    prev_cc = prev_cc.reset_index(drop=True)
    prev_cc['_rid'] = cudf.Series(range(len(prev_cc)))

    # Merge; the join may reorder rows.
    m = prev_cc[['vertex','cc_prev','_rid']].merge(
            next_cc[['vertex','cc_next']], on='vertex', how='left'
        )

    # Restore previous-component row order.
    m = m.sort_values('_rid').drop(columns=['_rid']).reset_index(drop=True)

    gp_prev = (
        m.groupby('cc_prev')
         .agg(
             min_cc_next=('cc_next', 'min'),
             max_cc_next=('cc_next', 'max'),
             non_null=('cc_next', 'count')   # Count excluding NaN
         )
         .reset_index()
    )
    totals_prev = m.groupby('cc_prev').size().reset_index(name='total')
    gp_prev = gp_prev.merge(totals_prev, on='cc_prev', how='left')

    gp_prev['n_nan']     = gp_prev['total'] - gp_prev['non_null']
    gp_prev['nan_ratio'] = gp_prev['n_nan'] / gp_prev['total']
    gp_prev['unsplit']   = (gp_prev['min_cc_next'] == gp_prev['max_cc_next']) & (gp_prev['non_null'] > 0)

    # Select previous components to remove, hold, or update.
    remove_prev_cc = gp_prev.loc[(gp_prev['nan_ratio'] > erosion_thr), 'cc_prev'].astype(prev_cc['cc_prev'].dtype)
    hold_prev_cc   = gp_prev.loc[gp_prev['unsplit'], 'cc_prev'].astype(prev_cc['cc_prev'].dtype)
    
    if isinstance(remove_prev_cc, cudf.DataFrame):
        remove_prev_cc = remove_prev_cc['cc_prev']

    if isinstance(hold_prev_cc, cudf.DataFrame):
        hold_prev_cc = hold_prev_cc['cc_prev']

    # Build all masks against the merged table.
    remove_mask_prev = m['cc_prev'].isin(remove_prev_cc.to_cupy())
    hold_mask_prev   = m['cc_prev'].isin(hold_prev_cc.to_cupy())

    remove_mask = (remove_mask_prev) | ((~hold_mask_prev) & m['cc_next'].isna())
    can_update_mask  = (~hold_mask_prev) & m['cc_next'].notna() 

    # Match dtypes before updating previous labels.
    offset  = m['cc_prev'].max() + 1
    new_ids = m['cc_next'].astype(prev_cc['cc_prev'].dtype) + offset

    # Apply label updates.
    prev_cc.loc[can_update_mask, 'cc_prev'] = new_ids.loc[can_update_mask]

    # Remove rejected previous components.
    prev_cc_final = prev_cc.loc[~remove_mask].reset_index(drop=True)
    next_cc_final =  prev_cc.loc[~remove_mask & ~hold_mask_prev].reset_index(drop=True)

    # Restore label column names.
    return prev_cc_final.rename(columns={'cc_prev': 'labels'}), next_cc_final.rename(columns={'cc_prev': 'labels'})

def label_propagation(df:cudf.DataFrame,labels_cp:torch.Tensor, n, thr, inverse = False):
    
    # Assign border points with vectorized operations.
    weight = df["weight"]
    src = df["src"]
    dst  = df["dst"]
    N = labels_cp.shape[0]

    for i in range(n):
        
        if inverse:
            # Propagate a cluster label to an adjacent noise point.
            mask1 = (labels_cp[src] == -1) & (labels_cp[dst] != -1)
            src_m   = src[mask1]
            dst_m   = dst[mask1]
            w_m     = weight[mask1]

            max_w = cp.full((N,), -cp.inf, dtype=w_m.dtype)
            cp.maximum.at(max_w, src_m, w_m)
                
            is_max  = (w_m == max_w[src_m]) & (w_m > thr)

            src_sel = src_m[is_max]
            dst_sel = dst_m[is_max]

            labels_cp[src_sel] = labels_cp[dst_sel]
        
        else:
            mask1 = (labels_cp[dst] == -1) & (labels_cp[src] != -1)
            src_m   = src[mask1]
            dst_m   = dst[mask1]
            w_m     = weight[mask1]

            N = labels_cp.shape[0]

            max_w = cp.full(N, -cp.inf, dtype=w_m.dtype)
            cp.maximum.at(max_w, dst_m, w_m)

            is_max  = (w_m == max_w[dst_m]) & (w_m > thr)

            src_sel = src_m[is_max]
            dst_sel = dst_m[is_max]

            labels_cp[dst_sel] = labels_cp[src_sel]

        #print((labels_cp != -1).sum()/labels_cp.shape[0])


def merge_connected_labels(df, labels_cp, thr=0.0):
    # Compute mean directed weights.
    valid = (labels_cp != -1)
    mask  = valid[df['src']] & valid[df['dst']]
    df_valid = df[mask].copy(deep=False)
    df_valid['src_lbl'] = labels_cp[df_valid['src']]
    df_valid['dst_lbl'] = labels_cp[df_valid['dst']]
    df_out = df_valid[df_valid['src_lbl'] != df_valid['dst_lbl']]

    grp_out = (
        df_out
        .groupby(['src_lbl','dst_lbl'])['weight']
        .mean()
        .reset_index()
    )
    grp_out = grp_out.rename(columns={'weight':'w_out'})
    
    idx = grp_out.groupby('src_lbl')['w_out'].idxmax()
    best = grp_out.take(idx).reset_index(drop=True)

    df_in = df_valid[df_valid['src_lbl'] == df_valid['dst_lbl']]
    grp_in = (
        df_in
        .groupby('src_lbl')['weight']
        .mean()
        .reset_index()
    )
    grp_in = grp_in.rename(columns={'weight':'w_in'})

    best = best.merge(grp_in, on='src_lbl', how='left')
    best = best[ best['w_out'] > (best['w_in'] - thr) ]

    if best.empty:
        return

    # Build the label graph and find connected components.
    G = cugraph.Graph(directed=False)
    G.from_cudf_edgelist(best, source='src_lbl', destination='dst_lbl')
    cc_df = cugraph.connected_components(G)

    # Convert directly to CuPy arrays.
    old_lbls = cp.asarray(cc_df['vertex'], dtype=cp.int32)
    new_lbls = cp.asarray(cc_df['labels'], dtype=cp.int32)

    # Build a lookup table and remap in place.
    max_lbl = int(labels_cp.max().item())
    lut = cp.arange(max_lbl + 1, dtype=cp.int32)
    lut[old_lbls] = new_lbls

    before = int(cp.unique(labels_cp[labels_cp!=-1]).size)
    labels_cp[:] = lut[labels_cp]

    # Report cluster counts before and after merging.
    after  = int(cp.unique(labels_cp[labels_cp!=-1]).size)
    #print(f"clusters: {before} → {after}")