from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np

from gcn_replication import ForwardResult, TrainingHistory


COLOR_CLASS_A = "#2563EB"
COLOR_CLASS_B = "#EA580C"
COLOR_UNLABELED = "#94A3B8"
COLOR_NODE5 = "#0D9488"
COLOR_GRID = "#E2E8F0"


def _set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _draw_annotated_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    title: str,
    row_labels: list[str],
    col_labels: list[str],
    cmap: str = "Blues",
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = ".4f",
) -> None:
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_title(title, pad=8)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=8.5)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8.5)

    m_min = float(matrix.min()) if vmin is None else vmin
    m_max = float(matrix.max()) if vmax is None else vmax
    mid = (m_min + m_max) / 2.0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if cmap == "coolwarm":
                text_color = "white" if abs(val) > 0.65 * max(abs(m_min), abs(m_max), 1e-6) else "#0F172A"
            else:
                text_color = "white" if val > mid else "#0F172A"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", color=text_color, fontsize=8.5, fontweight="normal")

    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)


def plot_graph_and_predictions(results: Dict[str, object], out_dir: Path) -> Path:
    """Gambar 1: Graf awal, graf prediksi GCN, dan bar probabilitas P(A) vs P(B)."""
    _set_plot_style()
    data = results["data_orig"]
    fwd: ForwardResult = results["fwd_orig"]

    pos = {0: (0.0, 0.85), 1: (0.0, -0.85), 2: (1.45, 0.0), 3: (2.9, 0.0)}
    edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
    g = nx.Graph()
    g.add_nodes_from(range(4))
    g.add_edges_from(edges)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.05, 1.05, 1.15]})

    # Panel 1: Graf Awal
    ax = axes[0]
    nx.draw_networkx_edges(g, pos, ax=ax, width=2.0, edge_color="#64748B")
    node_colors_init = [COLOR_CLASS_A, "#F1F5F9", "#F1F5F9", COLOR_CLASS_B]
    edge_colors_init = [COLOR_CLASS_A, "#475569", "#475569", COLOR_CLASS_B]
    for idx in range(4):
        is_labeled = bool(data.train_mask[idx].item())
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=[idx],
            node_color=[node_colors_init[idx]],
            edgecolors=[edge_colors_init[idx]],
            linewidths=2.4,
            node_size=750,
            ax=ax,
        )
        if not is_labeled:
            circ = plt.Circle(pos[idx], 0.21, fill=False, linestyle="--", edgecolor="#475569", linewidth=1.6, zorder=4)
            # Gunakan label teks jelas sebagai penanda node tak berlabel
        text_c = "white" if is_labeled else "#0F172A"
        ax.text(pos[idx][0], pos[idx][1], str(idx + 1), ha="center", va="center", color=text_c, fontweight="bold", fontsize=11, zorder=5)

    offsets_init = {
        0: (0.0, 0.34, "x1=[2, 0]\nKelas A (berlabel)"),
        1: (0.0, -0.38, "x2=[1, 1]\nLabel: ?"),
        2: (0.0, -0.38, "x3=[0, 1]\nLabel: ?"),
        3: (0.0, 0.34, "x4=[0, 2]\nKelas B (berlabel)"),
    }
    for idx, (dx, dy, txt) in offsets_init.items():
        ax.text(pos[idx][0] + dx, pos[idx][1] + dy, txt, ha="center", va="center", fontsize=8.5, color="#1E293B")

    ax.set_title("1. Graf Awal & Fitur Masukan")
    ax.set_xlim(-0.75, 3.65)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")

    # Panel 2: Graf Hasil Prediksi GCN
    ax = axes[1]
    nx.draw_networkx_edges(g, pos, ax=ax, width=2.0, edge_color="#64748B")
    for idx in range(4):
        pred_cls = int(fwd.preds[idx])
        fill_c = COLOR_CLASS_A if pred_cls == 0 else COLOR_CLASS_B
        is_labeled = bool(data.train_mask[idx].item())
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=[idx],
            node_color=[fill_c],
            edgecolors=["#0F172A" if is_labeled else "#FFFFFF"],
            linewidths=2.5 if is_labeled else 1.5,
            node_size=750,
            ax=ax,
        )
        ax.text(pos[idx][0], pos[idx][1], str(idx + 1), ha="center", va="center", color="white", fontweight="bold", fontsize=11, zorder=5)

    for idx in range(4):
        cls_name = "A" if fwd.preds[idx] == 0 else "B"
        p_win = fwd.probs[idx, fwd.preds[idx]]
        dy = 0.34 if idx in (0, 3) else -0.38
        tag = "latih" if bool(data.train_mask[idx].item()) else "prediksi"
        ax.text(
            pos[idx][0],
            pos[idx][1] + dy,
            f"Kelas {cls_name} ({p_win:.4f})\n[{tag}]",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#0F172A",
            fontweight="bold" if not bool(data.train_mask[idx].item()) else "normal",
        )

    patch_a = mpatches.Patch(color=COLOR_CLASS_A, label="Prediksi Kelas A (Olahraga)")
    patch_b = mpatches.Patch(color=COLOR_CLASS_B, label="Prediksi Kelas B (Musik)")
    ax.legend(handles=[patch_a, patch_b], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=8.5)
    ax.set_title("2. Prediksi GCN 2 Lapis (Simetris)")
    ax.set_xlim(-0.75, 3.65)
    ax.set_ylim(-1.5, 1.5)
    ax.axis("off")

    # Panel 3: Bar Probabilitas P(A) vs P(B)
    ax = axes[2]
    y_pos = np.arange(4)[::-1]
    pa = fwd.probs[:, 0]
    pb = fwd.probs[:, 1]
    ax.barh(y_pos, pa, color=COLOR_CLASS_A, height=0.55, label="P(A)")
    ax.barh(y_pos, pb, left=pa, color=COLOR_CLASS_B, height=0.55, label="P(B)")
    ax.axvline(0.5, color="#0F172A", linestyle="--", linewidth=1.2, label="Batas 0.5")

    for i, yp in enumerate(y_pos):
        ax.text(pa[i] / 2, yp, f"{pa[i]:.4f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(pa[i] + pb[i] / 2, yp, f"{pb[i]:.4f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Node 1 (A)", "Node 2 (?)", "Node 3 (?)", "Node 4 (B)"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Probabilitas Softmax")
    ax.set_title("3. Distribusi Probabilitas per Node")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Replikasi Tutorial GCN 2 Lapis: Graf, Prediksi, dan Probabilitas", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "01_graph_and_predictions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_matrices_and_normalization(results: Dict[str, object], out_dir: Path) -> Path:
    """Gambar 2: Heatmap alur matriks forward pass dan perbandingan normalisasi simetris vs baris."""
    _set_plot_style()
    fwd_sym: ForwardResult = results["fwd_orig"]
    fwd_row: ForwardResult = results["fwd_ex1"]

    nodes = ["N1", "N2", "N3", "N4"]
    fig = plt.figure(figsize=(16, 8.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.36)

    # Baris 1: Alur Forward Pass Simetris
    _draw_annotated_heatmap(fig.add_subplot(gs[0, 0]), fwd_sym.a_hat, r"$\hat{A}_{\mathrm{sym}}$", nodes, nodes, cmap="Blues", vmin=0, vmax=0.55)
    _draw_annotated_heatmap(fig.add_subplot(gs[0, 1]), fwd_sym.ax, r"$\hat{A}X$", nodes, ["F1", "F2"], cmap="YlGnBu", vmin=0, vmax=1.5)
    _draw_annotated_heatmap(fig.add_subplot(gs[0, 2]), fwd_sym.h1, r"$H^{(1)}$ (ReLU)", nodes, ["U1", "U2"], cmap="Greens", vmin=0, vmax=1.4)
    _draw_annotated_heatmap(fig.add_subplot(gs[0, 3]), fwd_sym.logits, r"Logit $Z$", nodes, ["zA", "zB"], cmap="coolwarm", vmin=-0.9, vmax=0.9)
    _draw_annotated_heatmap(fig.add_subplot(gs[0, 4]), fwd_sym.probs, r"Probabilitas $P$", nodes, ["P(A)", "P(B)"], cmap="Oranges", vmin=0, vmax=1.0)

    # Baris 2: Latihan 1 (Normalisasi Baris vs Simetris)
    _draw_annotated_heatmap(
        fig.add_subplot(gs[1, 0:2]),
        fwd_row.a_hat,
        r"Latihan 1: $\hat{A}_{\mathrm{row}} = \tilde{D}^{-1}\tilde{A}$ (Agregasi Rata-rata)",
        nodes,
        nodes,
        cmap="Purples",
        vmin=0,
        vmax=0.55,
    )

    ax_diff = fig.add_subplot(gs[1, 2])
    _draw_annotated_heatmap(
        ax_diff,
        fwd_row.probs,
        r"$P$ (Normalisasi Baris)",
        nodes,
        ["P(A)", "P(B)"],
        cmap="Oranges",
        vmin=0,
        vmax=1.0,
    )

    ax_bar = fig.add_subplot(gs[1, 3:5])
    x = np.arange(4)
    width = 0.36
    b1 = ax_bar.bar(x - 0.20, fwd_sym.probs[:, 0], width, label="Simetris (Tutorial)", color=COLOR_CLASS_A)
    b2 = ax_bar.bar(x + 0.20, fwd_row.probs[:, 0], width, label="Baris (Latihan 1)", color="#7C3AED")
    ax_bar.axhline(0.5, color="#0F172A", linestyle="--", linewidth=1.1, label="Batas Kelas A/B (0.5)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["Node 1", "Node 2", "Node 3", "Node 4"])
    ax_bar.set_ylim(0, 0.72)
    ax_bar.set_ylabel("Probabilitas Kelas A, P(A)")
    ax_bar.set_title("Perbandingan P(A): Simetris vs Normalisasi Baris")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(frameon=False, fontsize=8.5, loc="upper right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=7.2)

    fig.suptitle("Alur Matriks Forward Pass & Perbandingan Normalisasi (Latihan 1)", fontsize=13, fontweight="bold", y=0.98)
    out_path = out_dir / "02_matrices_and_normalization.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_graph_structure_impact(results: Dict[str, object], out_dir: Path) -> Path:
    """Gambar 3: Dampak penghapusan edge e4 (Latihan 2) dan penambahan node 5 (Latihan 4)."""
    _set_plot_style()
    fwd_orig: ForwardResult = results["fwd_orig"]
    fwd_ex2: ForwardResult = results["fwd_ex2"]
    mats_n5: Dict[str, np.ndarray] = results["mats_n5"]

    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    pos4 = {0: (0.0, 0.85), 1: (0.0, -0.85), 2: (1.45, 0.0), 3: (2.9, 0.0)}

    # Panel A: Graf Awal
    ax_a = fig.add_subplot(gs[0, 0])
    g_orig = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3)])
    nx.draw_networkx_edges(g_orig, pos4, ax=ax_a, edgelist=[(0, 1), (0, 2), (1, 2)], width=2.0, edge_color="#64748B")
    nx.draw_networkx_edges(g_orig, pos4, ax=ax_a, edgelist=[(2, 3)], width=2.8, edge_color="#DC2626")
    ax_a.text(2.17, 0.14, "e4 (3-4)", color="#DC2626", fontsize=8.5, ha="center", fontweight="bold")
    for idx in range(4):
        c = COLOR_CLASS_A if fwd_orig.preds[idx] == 0 else COLOR_CLASS_B
        nx.draw_networkx_nodes(g_orig, pos4, nodelist=[idx], node_color=[c], node_size=700, edgecolors="#0F172A", linewidths=1.5, ax=ax_a)
        ax_a.text(pos4[idx][0], pos4[idx][1], str(idx + 1), ha="center", va="center", color="white", fontweight="bold")
        dy = 0.34 if idx in (0, 3) else -0.36
        cls_lbl = "A" if fwd_orig.preds[idx] == 0 else "B"
        ax_a.text(pos4[idx][0], pos4[idx][1] + dy, f"Pred: {cls_lbl}\nP(A)={fwd_orig.probs[idx, 0]:.4f}", ha="center", va="center", fontsize=8.5)
    ax_a.set_title("A. Graf Awal: Node 3 Diprediksi B (Tarik oleh Node 4)")
    ax_a.set_xlim(-0.7, 3.6)
    ax_a.set_ylim(-1.45, 1.45)
    ax_a.axis("off")

    # Panel B: Latihan 2 (Hapus e4)
    ax_b = fig.add_subplot(gs[0, 1])
    g_no_e4 = nx.Graph()
    g_no_e4.add_nodes_from(range(4))
    g_no_e4.add_edges_from([(0, 1), (0, 2), (1, 2)])
    nx.draw_networkx_edges(g_no_e4, pos4, ax=ax_b, width=2.0, edge_color="#64748B")
    ax_b.plot([pos4[2][0], pos4[3][0]], [pos4[2][1], pos4[3][1]], linestyle=":", color="#CBD5E1", linewidth=2.0, zorder=1)
    ax_b.text(2.17, 0.15, "e4 dihapus", color="#64748B", fontsize=8.5, ha="center", style="italic")
    for idx in range(4):
        c = COLOR_CLASS_A if fwd_ex2.preds[idx] == 0 else COLOR_CLASS_B
        nx.draw_networkx_nodes(g_no_e4, pos4, nodelist=[idx], node_color=[c], node_size=700, edgecolors="#0F172A", linewidths=1.5, ax=ax_b)
        ax_b.text(pos4[idx][0], pos4[idx][1], str(idx + 1), ha="center", va="center", color="white", fontweight="bold")
        dy = 0.34 if idx in (0, 3) else -0.36
        cls_lbl = "A" if fwd_ex2.preds[idx] == 0 else "B"
        extra = " (Pindah ke A!)" if idx == 2 else ""
        ax_b.text(
            pos4[idx][0],
            pos4[idx][1] + dy,
            f"Pred: {cls_lbl}{extra}\nP(A)={fwd_ex2.probs[idx, 0]:.4f}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold" if idx == 2 else "normal",
        )
    ax_b.set_title("B. Latihan 2 (Tanpa e4): Node 3 Pindah ke Kelas A")
    ax_b.set_xlim(-0.7, 3.6)
    ax_b.set_ylim(-1.45, 1.45)
    ax_b.axis("off")

    # Panel C: Latihan 4 (Tambah Node 5)
    ax_c = fig.add_subplot(gs[1, 0])
    pos5 = {0: (0.0, 0.85), 1: (0.0, -0.85), 2: (1.45, 0.0), 3: (2.9, 0.0), 4: (-1.35, -0.85)}
    g_n5 = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3), (1, 4)])
    nx.draw_networkx_edges(g_n5, pos5, ax=ax_c, edgelist=[(0, 1), (0, 2), (1, 2), (2, 3)], width=2.0, edge_color="#64748B")
    nx.draw_networkx_edges(g_n5, pos5, ax=ax_c, edgelist=[(1, 4)], width=2.8, edge_color=COLOR_NODE5)
    colors5 = [COLOR_CLASS_A, COLOR_UNLABELED, COLOR_UNLABELED, COLOR_CLASS_B, COLOR_NODE5]
    for idx in range(5):
        nx.draw_networkx_nodes(g_n5, pos5, nodelist=[idx], node_color=[colors5[idx]], node_size=700, edgecolors="#0F172A", linewidths=1.5, ax=ax_c)
        ax_c.text(pos5[idx][0], pos5[idx][1], str(idx + 1), ha="center", va="center", color="white", fontweight="bold")
    labels5 = {
        0: (0.0, 0.34, "x1=[2,0] | D~=3"),
        1: (0.15, -0.35, "x2=[1,1] | D~=4 (naik)"),
        2: (0.0, 0.34, "x3=[0,1] | D~=4"),
        3: (0.0, 0.34, "x4=[0,2] | D~=2"),
        4: (0.0, 0.36, "Node 5 (baru)\nx5=[2,1] | D~=2"),
    }
    for idx, (dx, dy, txt) in labels5.items():
        ax_c.text(pos5[idx][0] + dx, pos5[idx][1] + dy, txt, ha="center", va="center", fontsize=8.2)
    ax_c.set_title("C. Latihan 4: Graf 5 Node (Node 5 Terhubung ke Node 2)")
    ax_c.set_xlim(-2.1, 3.6)
    ax_c.set_ylim(-1.45, 1.45)
    ax_c.axis("off")

    # Panel D: Heatmap A_hat 5x5
    ax_d = fig.add_subplot(gs[1, 1])
    n5_labels = ["N1", "N2", "N3", "N4", "N5"]
    _draw_annotated_heatmap(
        ax_d,
        mats_n5["A_hat_sym"],
        r"D. Latihan 4: Matriks $\hat{A}$ ($5 \times 5$) (Baris N1 & N2 Berbeda)",
        n5_labels,
        n5_labels,
        cmap="Teal" if "Teal" in plt.colormaps() else "BuGn",
        vmin=0,
        vmax=0.55,
    )

    fig.suptitle("Pengaruh Perubahan Struktur Graf pada Prediksi & Matriks Normalisasi", fontsize=13, fontweight="bold", y=0.98)
    out_path = out_dir / "03_graph_structure_impact.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_representation_space(results: Dict[str, object], out_dir: Path) -> Path:
    """Gambar 4: Perjalanan representasi 2D node dari X -> H^(1) -> Logit Z."""
    _set_plot_style()
    data = results["data_orig"]
    fwd: ForwardResult = results["fwd_orig"]
    x_init = data.x.numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    node_colors = [COLOR_CLASS_A, "#0EA5E9", "#F59E0B", COLOR_CLASS_B]
    node_names = ["Node 1 (A)", "Node 2 (?)", "Node 3 (?)", "Node 4 (B)"]

    # Panel 1: Fitur Awal X
    ax = axes[0]
    for i in range(4):
        ax.scatter(x_init[i, 0], x_init[i, 1], color=node_colors[i], s=140, edgecolors="#0F172A", linewidth=1.3, zorder=4)
        dx = 0.08 if i != 0 else -0.18
        dy = 0.09 if i != 3 else -0.14
        ax.text(x_init[i, 0] + dx, x_init[i, 1] + dy, f"{node_names[i]}\n({x_init[i,0]:.0f}, {x_init[i,1]:.0f})", fontsize=8.5)
    ax.set_title("1. Fitur Awal X (Terpisah Jelas)")
    ax.set_xlabel("Fitur 1 (Olahraga)")
    ax.set_ylabel("Fitur 2 (Musik)")
    ax.set_xlim(-0.35, 2.45)
    ax.set_ylim(-0.35, 2.35)
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)

    # Panel 2: Embedding H^(1)
    ax = axes[1]
    for i in range(4):
        ax.scatter(fwd.h1[i, 0], fwd.h1[i, 1], color=node_colors[i], s=140, edgecolors="#0F172A", linewidth=1.3, zorder=4)
    ax.annotate(
        f"Node 1 & 2 berhimpit!\n({fwd.h1[0,0]:.4f}, 0.0000)",
        xy=(fwd.h1[0, 0], fwd.h1[0, 1]),
        xytext=(0.24, 0.62),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(fwd.h1[2, 0] + 0.04, fwd.h1[2, 1], f"Node 3 (?)\n(0, {fwd.h1[2,1]:.4f})", fontsize=8.5, va="center")
    ax.text(fwd.h1[3, 0] + 0.04, fwd.h1[3, 1] - 0.05, f"Node 4 (B)\n(0, {fwd.h1[3,1]:.4f})", fontsize=8.5, va="center")
    ax.set_title(r"2. Hidden Embedding $H^{(1)}$ (Pasca-ReLU)")
    ax.set_xlabel("Unit 1 (Detektor Olahraga)")
    ax.set_ylabel("Unit 2 (Detektor Musik)")
    ax.set_xlim(-0.1, 0.65)
    ax.set_ylim(-0.15, 1.55)
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)

    # Panel 3: Ruang Logit Z
    ax = axes[2]
    grid_vals = np.linspace(-1.05, 1.05, 100)
    ax.fill_between(grid_vals, -1.05, grid_vals, color=COLOR_CLASS_A, alpha=0.07, label="Wilayah Kelas A (zA > zB)")
    ax.fill_between(grid_vals, grid_vals, 1.05, color=COLOR_CLASS_B, alpha=0.07, label="Wilayah Kelas B (zB > zA)")
    ax.plot(grid_vals, grid_vals, color="#0F172A", linestyle="--", linewidth=1.3, label="Batas Keputusan (zA = zB)")

    for i in range(4):
        ax.scatter(fwd.logits[i, 0], fwd.logits[i, 1], color=node_colors[i], s=140, edgecolors="#0F172A", linewidth=1.3, zorder=5)
    ax.text(fwd.logits[0, 0] + 0.05, fwd.logits[0, 1] - 0.14, f"Node 1 & 2\n({fwd.logits[0,0]:.4f}, {fwd.logits[0,1]:.4f})", fontsize=8.5)
    ax.text(fwd.logits[2, 0] + 0.06, fwd.logits[2, 1] + 0.04, f"Node 3\n({fwd.logits[2,0]:.4f}, {fwd.logits[2,1]:.4f})", fontsize=8.5)
    ax.text(fwd.logits[3, 0] + 0.07, fwd.logits[3, 1] - 0.06, f"Node 4\n({fwd.logits[3,0]:.4f}, {fwd.logits[3,1]:.4f})", fontsize=8.5)

    ax.set_title("3. Ruang Logit Z & Batas Keputusan")
    ax.set_xlabel(r"Logit Kelas A ($z_A$)")
    ax.set_ylabel(r"Logit Kelas B ($z_B$)")
    ax.set_xlim(-1.0, 0.75)
    ax.set_ylim(-0.75, 1.0)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8)
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)

    fig.suptitle("Transformasi Ruang Representasi Node di Setiap Lapisan GCN", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "04_representation_space.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_curves(training: Dict[str, TrainingHistory], out_dir: Path) -> Path:
    """Gambar 5: Kurva loss, probabilitas P(A), dan norma gradien selama 100 epoch."""
    _set_plot_style()
    sgd = training["SGD"]
    adam = training["Adam"]
    epochs = np.arange(len(sgd.losses))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Loss SGD vs Adam
    ax = axes[0]
    ax.plot(epochs, sgd.losses, color=COLOR_CLASS_A, linewidth=2.2, label=f"SGD (lr={sgd.lr}) -> {sgd.losses[-1]:.4f}")
    ax.plot(epochs, adam.losses, color=COLOR_CLASS_B, linewidth=2.2, linestyle="--", label=f"Adam (lr={adam.lr}) -> {adam.losses[-1]:.4f}")
    ax.scatter([0, 1], [sgd.losses[0], sgd.losses[1]], color="#0F172A", s=45, zorder=5)
    ax.annotate(
        f"Epoch 0: {sgd.losses[0]:.4f}\nEpoch 1: {sgd.losses[1]:.4f}",
        xy=(1, sgd.losses[1]),
        xytext=(15, sgd.losses[0] * 0.85),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.1},
        fontsize=8.5,
    )
    ax.set_title("1. Penurunan Cross-Entropy Loss (100 Epoch)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Loss $\mathcal{L}$")
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Evolusi P(A) tiap node pada SGD
    ax = axes[1]
    styles = [
        ("Node 1 (berlabel A)", COLOR_CLASS_A, "-"),
        ("Node 2 (unlabeled)", "#0EA5E9", "--"),
        ("Node 3 (unlabeled)", "#F59E0B", "-."),
        ("Node 4 (berlabel B)", COLOR_CLASS_B, "-"),
    ]
    for i, (lbl, col, ls) in enumerate(styles):
        ax.plot(epochs, sgd.probs_a[:, i], label=f"{lbl} ({sgd.probs_a[-1, i]:.3f})", color=col, linestyle=ls, linewidth=2.0)
    ax.axhline(0.5, color="#0F172A", linestyle=":", linewidth=1.2, label="Ambang 0.5")
    ax.set_title("2. Evolusi P(A) Tiap Node (SGD lr=0.5)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Probabilitas P(A)")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3: Norma Gradien
    ax = axes[2]
    ep_g = np.arange(len(sgd.grad_norm_w0))
    ax.plot(ep_g, sgd.grad_norm_w0, color="#1D4ED8", linewidth=2.0, label=r"SGD $\|\nabla W^{(0)}\|_F$")
    ax.plot(ep_g, sgd.grad_norm_w1, color="#60A5FA", linewidth=2.0, linestyle="--", label=r"SGD $\|\nabla W^{(1)}\|_F$")
    ax.plot(ep_g, adam.grad_norm_w0, color="#C2410C", linewidth=1.8, alpha=0.85, label=r"Adam $\|\nabla W^{(0)}\|_F$")
    ax.plot(ep_g, adam.grad_norm_w1, color="#FB923C", linewidth=1.8, linestyle="--", alpha=0.85, label=r"Adam $\|\nabla W^{(1)}\|_F$")
    ax.set_title("3. Dinamika Norma Gradien")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Norma Frobenius Gradien")
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Simulasi Pelatihan Multi-Epoch (Mulai dari Bobot Tutorial)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path = out_dir / "05_training_curves.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_visualizations(
    results: Dict[str, object],
    training: Dict[str, TrainingHistory],
    out_dir: str | Path = "outputs",
) -> list[Path]:
    """Hasilkan seluruh 5 file visualisasi PNG ke direktori keluaran."""
    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    return [
        plot_graph_and_predictions(results, output_path),
        plot_matrices_and_normalization(results, output_path),
        plot_graph_structure_impact(results, output_path),
        plot_representation_space(results, output_path),
        plot_training_curves(training, output_path),
    ]
