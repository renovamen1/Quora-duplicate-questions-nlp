import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit


def make_connected_component_split(
    df: pd.DataFrame,
    qid1_col: str = "qid1",
    qid2_col: str = "qid2",
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign each row to 'train', 'val', or 'test' with zero qid leakage across splits."""
    # 1. Map all unique qids to contiguous integer node indices [0, N_nodes - 1]
    unique_qids = pd.Index(
        np.unique(np.concatenate([df[qid1_col].to_numpy(), df[qid2_col].to_numpy()]))
    )
    qid_to_node = pd.Series(np.arange(len(unique_qids)), index=unique_qids)

    u = qid_to_node.loc[df[qid1_col]].to_numpy()
    v = qid_to_node.loc[df[qid2_col]].to_numpy()

    # 2. Build sparse adjacency matrix and extract connected components
    n_nodes = len(unique_qids)
    data = np.ones(len(df), dtype=np.int8)
    adj = coo_matrix((data, (u, v)), shape=(n_nodes, n_nodes))
    adj = adj + adj.T  # make undirected

    _, node_to_comp = connected_components(csgraph=adj, directed=False, return_labels=True)

    # Every row's edge connects two nodes in the same connected component
    row_comp = node_to_comp[u]

    # 3. Split unique component IDs into train, val, and test groups
    all_idx = np.arange(len(df))
    temp_size = val_size + test_size

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=temp_size, random_state=random_state)
    train_idx, temp_idx = next(gss_outer.split(all_idx, groups=row_comp))

    rel_test_size = test_size / temp_size
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=rel_test_size, random_state=random_state)
    val_rel_idx, test_rel_idx = next(gss_inner.split(temp_idx, groups=row_comp[temp_idx]))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    out = df.copy()
    out["component_id"] = row_comp
    out["split"] = ""
    out.loc[train_idx, "split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    return out