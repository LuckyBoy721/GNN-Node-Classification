from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, SimpleConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops, to_dense_adj


TUTORIAL_W_INIT = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)


@dataclass
class ForwardResult:
    a_hat: np.ndarray
    ax: np.ndarray
    pre_relu: np.ndarray
    h1: np.ndarray
    ah1: np.ndarray
    logits: np.ndarray
    probs: np.ndarray
    preds: np.ndarray


@dataclass
class TrainingHistory:
    optimizer_name: str
    lr: float
    losses: List[float]
    probs_a: np.ndarray  # shape [epochs + 1, 4]
    grad_norm_w0: List[float]
    grad_norm_w1: List[float]


def _undirected_edge_index(undirected_pairs: List[Tuple[int, int]]) -> torch.Tensor:
    """Bangun edge_index PyG berarah (0-indexed) dari daftar edge tak berarah."""
    directed: List[Tuple[int, int]] = []
    for u, v in undirected_pairs:
        directed.append((u, v))
        directed.append((v, u))
    return torch.tensor(directed, dtype=torch.long).t().contiguous()


def build_tutorial_graph() -> Data:
    """Graf awal tutorial: 4 node, 4 edge undirected, fitur X (4x2), label pada node 1 & 4."""
    x = torch.tensor(
        [
            [2.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 2.0],
        ],
        dtype=torch.float32,
    )
    edge_index = _undirected_edge_index([(0, 1), (0, 2), (1, 2), (2, 3)])
    y = torch.tensor([0, -1, -1, 1], dtype=torch.long)  # 0=Kelas A, 1=Kelas B, -1=unlabeled
    train_mask = torch.tensor([True, False, False, True], dtype=torch.bool)
    return Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask)


def build_graph_without_e4() -> Data:
    """Graf Latihan 2: hapus edge e4 (node 3 - node 4, indeks 2-3)."""
    data = build_tutorial_graph()
    data.edge_index = _undirected_edge_index([(0, 1), (0, 2), (1, 2)])
    return data


def build_graph_with_node5() -> Data:
    """Graf Latihan 4: tambah node 5 (indeks 4) berfitur [2, 1] terhubung ke node 2 (indeks 1)."""
    x = torch.tensor(
        [
            [2.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [2.0, 1.0],
        ],
        dtype=torch.float32,
    )
    edge_index = _undirected_edge_index([(0, 1), (0, 2), (1, 2), (2, 3), (1, 4)])
    y = torch.tensor([0, -1, -1, 1, -1], dtype=torch.long)
    train_mask = torch.tensor([True, False, False, True, False], dtype=torch.bool)
    return Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask)


def compute_graph_matrices(num_nodes: int, edge_index: torch.Tensor) -> Dict[str, np.ndarray]:
    """Hitung A, D, A_tilde, D_tilde, A_hat_sym (termasuk validasi gcn_norm PyG), dan A_hat_row."""
    adj = to_dense_adj(edge_index, max_num_nodes=num_nodes)[0].numpy()
    deg = np.diag(adj.sum(axis=1))
    a_tilde = adj + np.eye(num_nodes, dtype=np.float32)
    d_tilde_vec = a_tilde.sum(axis=1)
    d_tilde = np.diag(d_tilde_vec)

    d_inv_sqrt = np.diag(1.0 / np.sqrt(d_tilde_vec))
    a_hat_sym = d_inv_sqrt @ a_tilde @ d_inv_sqrt

    d_inv = np.diag(1.0 / d_tilde_vec)
    a_hat_row = d_inv @ a_tilde

    # Validasi silang dengan gcn_norm milik PyTorch Geometric
    ei_norm, ew_norm = gcn_norm(edge_index, num_nodes=num_nodes, add_self_loops=True)
    a_hat_pyg = to_dense_adj(ei_norm, edge_attr=ew_norm, max_num_nodes=num_nodes)[0].numpy()
    np.testing.assert_allclose(a_hat_sym, a_hat_pyg, atol=1e-6)

    return {
        "A": adj,
        "D": deg,
        "A_tilde": a_tilde,
        "D_tilde": d_tilde,
        "A_hat_sym": a_hat_sym,
        "A_hat_row": a_hat_row,
    }


class TutorialGCN(nn.Module):
    """GCN 2 lapis sesuai arsitektur tutorial menggunakan PyTorch Geometric GCNConv."""

    def __init__(self, in_channels: int = 2, hidden_channels: int = 2, out_channels: int = 2) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels, bias=False, add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(hidden_channels, out_channels, bias=False, add_self_loops=True, normalize=True)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.conv1(x, edge_index))
        logits = self.conv2(h1, edge_index)
        return logits

    def forward_with_intermediates(self, x: torch.Tensor, edge_index: torch.Tensor) -> ForwardResult:
        """Menjalankan forward pass GCNConv sekaligus mencatat representasi per tahap."""
        num_nodes = x.size(0)
        mats = compute_graph_matrices(num_nodes, edge_index)
        a_hat = torch.tensor(mats["A_hat_sym"], dtype=torch.float32)

        with torch.no_grad():
            ax = a_hat @ x
            pre_relu = self.conv1(x, edge_index)
            h1 = F.relu(pre_relu)
            ah1 = a_hat @ h1
            logits = self.conv2(h1, edge_index)
            probs = F.softmax(logits, dim=-1)

            # Verifikasi kesamaan aljabar matriks manual vs PyG GCNConv
            w0 = self.conv1.lin.weight.t()
            w1 = self.conv2.lin.weight.t()
            torch.testing.assert_close(pre_relu, ax @ w0, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(logits, ah1 @ w1, atol=1e-6, rtol=1e-6)

        return ForwardResult(
            a_hat=mats["A_hat_sym"],
            ax=ax.numpy(),
            pre_relu=pre_relu.numpy(),
            h1=h1.numpy(),
            ah1=ah1.numpy(),
            logits=logits.numpy(),
            probs=probs.numpy(),
            preds=probs.argmax(dim=-1).numpy(),
        )


class RowNormGCN(nn.Module):
    """GCN 2 lapis dengan normalisasi baris A_hat = D_tilde^-1 A_tilde (Latihan 1) via PyG SimpleConv."""

    def __init__(self, in_channels: int = 2, hidden_channels: int = 2, out_channels: int = 2) -> None:
        super().__init__()
        self.agg1 = SimpleConv(aggr="mean")
        self.lin1 = nn.Linear(in_channels, hidden_channels, bias=False)
        self.agg2 = SimpleConv(aggr="mean")
        self.lin2 = nn.Linear(hidden_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        ei_loops, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        ax = self.agg1(x, ei_loops)
        h1 = F.relu(self.lin1(ax))
        ah1 = self.agg2(h1, ei_loops)
        return self.lin2(ah1)

    def forward_with_intermediates(self, x: torch.Tensor, edge_index: torch.Tensor) -> ForwardResult:
        num_nodes = x.size(0)
        mats = compute_graph_matrices(num_nodes, edge_index)
        ei_loops, _ = add_self_loops(edge_index, num_nodes=num_nodes)

        with torch.no_grad():
            ax = self.agg1(x, ei_loops)
            pre_relu = self.lin1(ax)
            h1 = F.relu(pre_relu)
            ah1 = self.agg2(h1, ei_loops)
            logits = self.lin2(ah1)
            probs = F.softmax(logits, dim=-1)

        return ForwardResult(
            a_hat=mats["A_hat_row"],
            ax=ax.numpy(),
            pre_relu=pre_relu.numpy(),
            h1=h1.numpy(),
            ah1=ah1.numpy(),
            logits=logits.numpy(),
            probs=probs.numpy(),
            preds=probs.argmax(dim=-1).numpy(),
        )


def init_tutorial_weights(model: TutorialGCN | RowNormGCN) -> None:
    """Inisialisasi W^(0) dan W^(1) sesuai Bagian 6 PDF: [[1, -1], [-1, 1]]."""
    with torch.no_grad():
        if isinstance(model, TutorialGCN):
            model.conv1.lin.weight.copy_(TUTORIAL_W_INIT.t())
            model.conv2.lin.weight.copy_(TUTORIAL_W_INIT.t())
        else:
            model.lin1.weight.copy_(TUTORIAL_W_INIT.t())
            model.lin2.weight.copy_(TUTORIAL_W_INIT.t())


def compute_manual_gradients(
    a_hat: np.ndarray,
    ax: np.ndarray,
    pre_relu: np.ndarray,
    ah1: np.ndarray,
    probs: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    w1: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Hitung gradien manual G, dL/dW^(1), dL/dH^(1), dan dL/dW^(0) sesuai Bagian 10 & Latihan 3."""
    n_labeled = int(train_mask.sum())
    num_classes = probs.shape[1]
    y_onehot = np.zeros_like(probs)
    for idx in np.where(train_mask)[0]:
        y_onehot[idx, y[idx]] = 1.0

    g = np.zeros_like(probs)
    g[train_mask] = (probs[train_mask] - y_onehot[train_mask]) / n_labeled

    dl_dw1 = ah1.T @ g
    dl_dh1 = a_hat.T @ g @ w1.T
    relu_mask = (pre_relu > 0).astype(np.float32)
    dl_du = dl_dh1 * relu_mask
    dl_dw0 = ax.T @ dl_du

    return {
        "G": g,
        "dL_dW1": dl_dw1,
        "dL_dH1": dl_dh1,
        "relu_mask": relu_mask,
        "dL_dW0": dl_dw0,
    }


def run_tutorial_and_exercises() -> Dict[str, object]:
    """Jalankan replikasi tutorial utama + Latihan 1-4 beserta verifikasi numerik."""
    data = build_tutorial_graph()
    mats_orig = compute_graph_matrices(data.num_nodes, data.edge_index)

    # --- Tutorial Utama ---
    model = TutorialGCN()
    init_tutorial_weights(model)
    fwd_orig = model.forward_with_intermediates(data.x, data.edge_index)

    # Verifikasi probabilitas tutorial (Bagian 9.2 PDF)
    expected_p = np.array(
        [
            [0.5707, 0.4293],
            [0.5707, 0.4293],
            [0.3295, 0.6705],
            [0.1649, 0.8351],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(fwd_orig.probs, expected_p, atol=1e-4)

    # Hitung loss & gradien autograd PyTorch
    model.zero_grad()
    logits = model(data.x, data.edge_index)
    loss_initial = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
    loss_initial.backward()

    grad_w0_autograd = model.conv1.lin.weight.grad.t().detach().numpy().copy()
    grad_w1_autograd = model.conv2.lin.weight.grad.t().detach().numpy().copy()

    manual_grads = compute_manual_gradients(
        a_hat=fwd_orig.a_hat,
        ax=fwd_orig.ax,
        pre_relu=fwd_orig.pre_relu,
        ah1=fwd_orig.ah1,
        probs=fwd_orig.probs,
        y=data.y.numpy(),
        train_mask=data.train_mask.numpy(),
        w1=model.conv2.lin.weight.t().detach().numpy(),
    )

    # Verifikasi autograd vs rumus manual (Bagian 10.3 & Latihan 3)
    np.testing.assert_allclose(grad_w1_autograd, manual_grads["dL_dW1"], atol=1e-5)
    np.testing.assert_allclose(grad_w0_autograd, manual_grads["dL_dW0"], atol=1e-5)

    # Satu langkah update W^(1) saja (eta = 0.5) sesuai Bagian 10.4 - 10.5 PDF
    eta = 0.5
    model_w1_only = TutorialGCN()
    init_tutorial_weights(model_w1_only)
    with torch.no_grad():
        w1_updated = model_w1_only.conv2.lin.weight.t() - eta * torch.tensor(grad_w1_autograd)
        model_w1_only.conv2.lin.weight.copy_(w1_updated.t())
        loss_after_w1 = F.cross_entropy(
            model_w1_only(data.x, data.edge_index)[data.train_mask], data.y[data.train_mask]
        ).item()
    assert abs(loss_initial.item() - 0.3706) < 2e-4
    assert abs(loss_after_w1 - 0.3658) < 2e-4

    # Satu langkah update penuh (W^(0) dan W^(1), eta = 0.5)
    model_both = TutorialGCN()
    init_tutorial_weights(model_both)
    with torch.no_grad():
        w0_updated = model_both.conv1.lin.weight.t() - eta * torch.tensor(grad_w0_autograd)
        w1_updated = model_both.conv2.lin.weight.t() - eta * torch.tensor(grad_w1_autograd)
        model_both.conv1.lin.weight.copy_(w0_updated.t())
        model_both.conv2.lin.weight.copy_(w1_updated.t())
        loss_after_both = F.cross_entropy(
            model_both(data.x, data.edge_index)[data.train_mask], data.y[data.train_mask]
        ).item()

    # --- Latihan 1: Normalisasi Baris ---
    row_model = RowNormGCN()
    init_tutorial_weights(row_model)
    fwd_ex1 = row_model.forward_with_intermediates(data.x, data.edge_index)
    np.testing.assert_allclose(fwd_ex1.probs[:, 0], [0.5690, 0.5690, 0.3678, 0.1480], atol=1e-4)

    # --- Latihan 2: Hapus edge e4 (3-4), normalisasi simetris ---
    data_no_e4 = build_graph_without_e4()
    fwd_ex2 = model.forward_with_intermediates(data_no_e4.x, data_no_e4.edge_index)
    assert abs(fwd_ex2.probs[2, 0] - 0.6608) < 1e-4
    assert fwd_ex2.preds[2] == 0  # Node 3 berpindah ke kelas A

    # --- Latihan 4: Tambah node 5 berfitur [2, 1] terhubung ke node 2 ---
    data_n5 = build_graph_with_node5()
    mats_n5 = compute_graph_matrices(data_n5.num_nodes, data_n5.edge_index)
    assert mats_n5["A"].shape == (5, 5)
    np.testing.assert_allclose(np.diag(mats_n5["D_tilde"]), [3.0, 4.0, 4.0, 2.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(mats_n5["A_hat_sym"], mats_n5["A_hat_sym"].T, atol=1e-6)

    return {
        "data_orig": data,
        "data_no_e4": data_no_e4,
        "data_n5": data_n5,
        "mats_orig": mats_orig,
        "mats_n5": mats_n5,
        "fwd_orig": fwd_orig,
        "fwd_ex1": fwd_ex1,
        "fwd_ex2": fwd_ex2,
        "loss_initial": float(loss_initial.item()),
        "loss_after_w1": float(loss_after_w1),
        "loss_after_both": float(loss_after_both),
        "w1_updated": w1_updated.numpy(),
        "grad_w0_autograd": grad_w0_autograd,
        "grad_w1_autograd": grad_w1_autograd,
        "manual_grads": manual_grads,
    }


def _train_single_run(optimizer_name: str, lr: float, epochs: int = 100) -> TrainingHistory:
    data = build_tutorial_graph()
    model = TutorialGCN()
    init_tutorial_weights(model)

    if optimizer_name.lower() == "sgd":
        optimizer: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Optimizer tidak dikenal: {optimizer_name}")

    losses: List[float] = []
    probs_a_list: List[np.ndarray] = []
    grad_norm_w0: List[float] = []
    grad_norm_w1: List[float] = []

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        probs = F.softmax(logits.detach(), dim=-1)[:, 0].numpy()

        losses.append(float(loss.item()))
        probs_a_list.append(probs)

        loss.backward()
        g0 = model.conv1.lin.weight.grad.norm().item()
        g1 = model.conv2.lin.weight.grad.norm().item()
        grad_norm_w0.append(float(g0))
        grad_norm_w1.append(float(g1))

        optimizer.step()

    with torch.no_grad():
        final_logits = model(data.x, data.edge_index)
        final_loss = F.cross_entropy(final_logits[data.train_mask], data.y[data.train_mask]).item()
        final_probs = F.softmax(final_logits, dim=-1)[:, 0].numpy()
        losses.append(float(final_loss))
        probs_a_list.append(final_probs)

    return TrainingHistory(
        optimizer_name=optimizer_name,
        lr=lr,
        losses=losses,
        probs_a=np.vstack(probs_a_list),
        grad_norm_w0=grad_norm_w0,
        grad_norm_w1=grad_norm_w1,
    )


def run_training_comparison(epochs: int = 100) -> Dict[str, TrainingHistory]:
    """Jalankan simulasi training 100 epoch dengan SGD (lr=0.5) dan Adam (lr=0.01)."""
    sgd_hist = _train_single_run("SGD", lr=0.5, epochs=epochs)
    adam_hist = _train_single_run("Adam", lr=0.01, epochs=epochs)

    assert sgd_hist.losses[-1] < sgd_hist.losses[0]
    assert adam_hist.losses[-1] < adam_hist.losses[0]

    return {"SGD": sgd_hist, "Adam": adam_hist}
