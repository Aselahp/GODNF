"""Download and preprocess the datasets used in the paper.

Each dataset is saved as a dictionary of tensors that torch.load can read with
weights_only=True:

  data/node/<name>.pt
      x_index     positions of nonzero node features [2, num_nonzero]
      x_value     values of nonzero node features [num_nonzero]
      x_shape     [num_nodes, num_features]
      y           class labels [num_nodes]
      edge_index  [2, num_edges]
      train, val, test  official split indices (ogbn-arxiv only)

  data/influence/<name>_<process>.pt
      edge_index  [2, num_edges]
      seeds       seed indicators [num_sets, num_nodes]
      targets     activation probabilities [num_sets, num_nodes]

All graphs are stored as undirected graphs without self-loops, with both
directions of every edge listed.
"""

import argparse
import gzip
import io
import pickle
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch


GITHUB = "https://raw.githubusercontent.com"
CITATION_FULL = f"{GITHUB}/abojchevski/graph2gauss/240248289d38c22ba28ea8e56b7d6873e291499b/data"
PLANETOID = f"{GITHUB}/kimiyoung/planetoid/af6abf468a772cc055bec88c52e4d6f51b7c37e3/data"
GEOM_GCN = f"{GITHUB}/graphdml-uiuc-jlu/geom-gcn/1124af17444d7fd09686504ec46caa3f39f4f632/new_data"
HETEROPHILOUS = f"{GITHUB}/yandex-research/heterophilous-graphs/a431395582e929d88271309716bea4fe24ce6318/data"
DEEPIM = f"{GITHUB}/triplej0079/DeepIM/1af57b366d06ecda4c332520532346b0ca0c639c/data"
ARXIV = "http://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"

PROCESSES = ("IC", "LT", "SIS")


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


class LegacyUnpickler(pickle.Unpickler):
    """Read pickles written with old NumPy, SciPy, and PyTorch versions.

    Unpickling can run arbitrary code, so only use this on the pinned sources.
    """

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), weights_only=False)
        if module == "scipy.sparse.csr":
            module = "scipy.sparse"
        if module == "numpy.core.multiarray" and int(np.__version__.split(".")[0]) >= 2:
            module = "numpy._core.multiarray"
        return super().find_class(module, name)


def undirected(row, col, num_nodes):
    """Return a deduplicated edge list with both directions and no self-loops."""
    row, col = np.asarray(row, np.int64), np.asarray(col, np.int64)
    keep = row != col
    row, col = row[keep], col[keep]
    keys = np.unique(np.concatenate([row * num_nodes + col, col * num_nodes + row]))
    return torch.from_numpy(np.stack([keys // num_nodes, keys % num_nodes]))


def node_data(features, labels, row, col, **split):
    features = sp.coo_matrix(features)
    return {
        "x_index": torch.from_numpy(np.stack([features.row, features.col]).astype(np.int64)),
        "x_value": torch.from_numpy(features.data.astype(np.float32)),
        "x_shape": torch.tensor(features.shape),
        "y": torch.from_numpy(np.asarray(labels, np.int64)),
        "edge_index": undirected(row, col, features.shape[0]),
        **split,
    }


def citation_full(name):
    with np.load(io.BytesIO(fetch(f"{CITATION_FULL}/{name}.npz"))) as raw:
        features, adjacency = (
            sp.csr_matrix((raw[f"{key}_data"], raw[f"{key}_indices"], raw[f"{key}_indptr"]),
                          shape=raw[f"{key}_shape"])
            for key in ("attr", "adj"))
        return node_data(features, raw["labels"], *adjacency.nonzero())


def planetoid(name):
    def load(part):
        data = fetch(f"{PLANETOID}/ind.{name}.{part}")
        return LegacyUnpickler(io.BytesIO(data), encoding="latin1").load()

    test_index = np.array(fetch(f"{PLANETOID}/ind.{name}.test.index").split(), np.int64)
    train_x, test_x = load("allx"), load("tx")
    num_nodes = test_index.max() + 1
    # The test rows are stored out of order. Citeseer also omits 15 isolated
    # nodes, which keep zero features and label 0 as in PyTorch Geometric.
    features = sp.lil_matrix((num_nodes, train_x.shape[1]), dtype=np.float32)
    features[:train_x.shape[0]] = train_x
    features[test_index] = test_x
    labels = np.zeros(num_nodes, np.int64)
    labels[:train_x.shape[0]] = load("ally").argmax(1)
    labels[test_index] = load("ty").argmax(1)
    edges = np.array([(i, j) for i, neighbors in load("graph").items() for j in neighbors])
    return node_data(features, labels, *edges.T)


def geom_gcn(name):
    edges = np.loadtxt(io.BytesIO(fetch(f"{GEOM_GCN}/{name}/out1_graph_edges.txt")),
                       dtype=np.int64, skiprows=1)
    lines = fetch(f"{GEOM_GCN}/{name}/out1_node_feature_label.txt").decode().splitlines()[1:]
    nodes, values, labels = zip(*(line.split("\t") for line in lines))
    values = [np.array(value.split(","), np.int64) for value in values]
    if name == "film":
        # Film lists the indices of the active features.
        features = np.zeros((len(nodes), max(value.max() for value in values) + 1))
        for row, active in zip(features, values):
            row[active] = 1
    else:
        features = np.stack(values)
    order = np.argsort(np.array(nodes, np.int64))
    return node_data(features[order], np.array(labels, np.int64)[order], *edges.T)


def heterophilous(name):
    with np.load(io.BytesIO(fetch(f"{HETEROPHILOUS}/{name}.npz"))) as raw:
        return node_data(raw["node_features"], raw["node_labels"], *raw["edges"].T)


def ogbn_arxiv(name):
    with zipfile.ZipFile(io.BytesIO(fetch(ARXIV))) as archive:
        def read(path, dtype):
            with gzip.open(archive.open(f"arxiv/{path}.csv.gz"), "rt") as file:
                return np.loadtxt(file, dtype=dtype, delimiter=",")

        split = {key: torch.from_numpy(read(f"split/time/{source}", np.int64))
                 for key, source in (("train", "train"), ("val", "valid"), ("test", "test"))}
        return node_data(read("raw/node-feat", np.float32), read("raw/node-label", np.int64),
                         *read("raw/edge", np.int64).T, **split)


def influence(name, process):
    # The suffix 100 denotes seed sets that contain 10% of the nodes.
    data = fetch(f"{DEEPIM}/{name}_mean_{process}100.SG")
    raw = LegacyUnpickler(io.BytesIO(data)).load()
    pairs = raw["inverse_pairs"]
    return {
        "edge_index": undirected(*raw["adj"].nonzero(), raw["adj"].shape[0]),
        "seeds": pairs[..., 0].clone(),
        "targets": pairs[..., 1].clone(),
    }


# Dataset name: (loader, name used by the source).
NODE_DATASETS = {
    "cora_ml": (citation_full, "cora_ml"),
    "cora_full": (citation_full, "cora"),
    "dblp": (citation_full, "dblp"),
    "citeseer": (planetoid, "citeseer"),
    "pubmed": (planetoid, "pubmed"),
    "texas": (geom_gcn, "texas"),
    "cornell": (geom_gcn, "cornell"),
    "wisconsin": (geom_gcn, "wisconsin"),
    "film": (geom_gcn, "film"),
    "amazon_ratings": (heterophilous, "amazon_ratings"),
    "roman_empire": (heterophilous, "roman_empire"),
    "tolokers": (heterophilous, "tolokers"),
    "questions": (heterophilous, "questions"),
    "ogbn_arxiv": (ogbn_arxiv, "arxiv"),
}
INFLUENCE_DATASETS = ("jazz", "cora_ml", "netscience", "power_grid")


def save(path, load, *args):
    if path.exists():
        print(f"{path}: already downloaded")
        return True
    try:
        data = load(*args)
    except OSError as error:
        print(f"{path}: download failed ({error})")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so that an interruption leaves no partial file.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        torch.save(data, file)
    shutil.move(file.name, path)
    is_node_data = "x_shape" in data
    num_nodes = data["x_shape"][0] if is_node_data else data["seeds"].size(1)
    summary = f"{num_nodes} nodes, {data['edge_index'].size(1) // 2} undirected edges"
    if is_node_data:
        summary += f", {data['x_shape'][1]} features, {data['y'].unique().numel()} classes"
    else:
        summary += f", {data['seeds'].size(0)} seed sets"
    print(f"{path}: {summary}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download the datasets used in the paper.")
    parser.add_argument("--task", choices=("all", "node", "influence"), default="all")
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        choices=sorted({*NODE_DATASETS, *INFLUENCE_DATASETS}),
                        help="only download these datasets (default: all)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    done = []
    if args.task != "influence":
        for name, (load, source) in NODE_DATASETS.items():
            if not args.datasets or name in args.datasets:
                done.append(save(args.data_dir / "node" / f"{name}.pt", load, source))
    if args.task != "node":
        for name in INFLUENCE_DATASETS:
            if not args.datasets or name in args.datasets:
                for process in PROCESSES:
                    path = args.data_dir / "influence" / f"{name}_{process}.pt"
                    done.append(save(path, influence, name, process))
    if not all(done):
        raise SystemExit("Some downloads failed. Run the script again to retry them.")


if __name__ == "__main__":
    main()
