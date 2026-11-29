from __future__ import annotations

from pathlib import Path
import numpy as np

from gcn_replication import run_training_comparison, run_tutorial_and_exercises
from visualize import generate_all_visualizations


def _print_matrix(title: str, mat: np.ndarray, decimals: int = 4) -> None:
    print(f"\n{title} (shape={mat.shape}):")
    with np.printoptions(precision=decimals, suppress=True):
        print(mat)


def main() -> None:
    np.set_printoptions(precision=4, suppress=True)

    print("=" * 72)
    print("REPLIKASI TUTORIAL GCN 2 LAPIS (PYTORCH + PYTORCH GEOMETRIC)")
    print("=" * 72)

    results = run_tutorial_and_exercises()
    mats_orig = results["mats_orig"]
    fwd_orig = results["fwd_orig"]

    # Bagian 4-9: Matriks graf & forward pass tutorial
    _print_matrix("Adjacency A", mats_orig["A"], decimals=0)
    _print_matrix("Degree dengan self-loop D_tilde", mats_orig["D_tilde"], decimals=0)
    _print_matrix("Normalized Adjacency A_hat (simetris, cocok dg gcn_norm PyG)", fwd_orig.a_hat)
    _print_matrix("Agregasi Lapisan 1 (A_hat * X)", fwd_orig.ax)
    _print_matrix("Embedding H^(1) = ReLU(A_hat * X * W^(0))", fwd_orig.h1)
    _print_matrix("Agregasi Lapisan 2 (A_hat * H^(1))", fwd_orig.ah1)
    _print_matrix("Logit Keluaran Z", fwd_orig.logits)
    _print_matrix("Probabilitas Softmax P = [P(A), P(B)]", fwd_orig.probs)

    cls_map = {0: "A", 1: "B"}
    print("\nPrediksi Kelas Awal:")
    for i in range(4):
        print(f"  Node {i + 1}: Kelas {cls_map[int(fwd_orig.preds[i])]} (P(A)={fwd_orig.probs[i, 0]:.4f}, P(B)={fwd_orig.probs[i, 1]:.4f})")

    # Bagian 10: Loss & 1 langkah pembaruan bobot
    print("\n" + "-" * 72)
    print("LOSS, GRADIEN (AUTOGRAD VS MANUAL), DAN PEMBARUAN BOBOT")
    print("-" * 72)
    print(f"Loss awal (V_L = {{1, 4}}): {results['loss_initial']:.4f}")
    _print_matrix("Gradien terhadap W^(1) [PyG Autograd]", results["grad_w1_autograd"])
    _print_matrix("Gradien terhadap W^(1) [Rumus Manual]", results["manual_grads"]["dL_dW1"])
    print(f"Loss setelah 1 langkah update W^(1) saja (eta=0.5): {results['loss_after_w1']:.4f}")
    print(f"Loss setelah 1 langkah update W^(0) & W^(1) (eta=0.5): {results['loss_after_both']:.4f}")

    # Latihan 1
    print("\n" + "-" * 72)
    print("LATIHAN 1: NORMALISASI BARIS A_hat = D_tilde^-1 A_tilde (SimpleConv)")
    print("-" * 72)
    fwd_ex1 = results["fwd_ex1"]
    _print_matrix("A_hat_row", fwd_ex1.a_hat)
    _print_matrix("Probabilitas P (Latihan 1)", fwd_ex1.probs)
    print("P(A) per node:", [round(float(x), 4) for x in fwd_ex1.probs[:, 0]])

    # Latihan 2
    print("\n" + "-" * 72)
    print("LATIHAN 2: HAPUS EDGE e4 (3-4), NORMALISASI SIMETRIS")
    print("-" * 72)
    fwd_ex2 = results["fwd_ex2"]
    _print_matrix("A_hat (tanpa e4)", fwd_ex2.a_hat)
    _print_matrix("Probabilitas P (Latihan 2)", fwd_ex2.probs)
    print(f"Prediksi Node 3: Kelas {cls_map[int(fwd_ex2.preds[2])]} dengan P(A)={fwd_ex2.probs[2, 0]:.4f}")

    # Latihan 3
    print("\n" + "-" * 72)
    print("LATIHAN 3: GRADIEN dL/dW^(0)")
    print("-" * 72)
    _print_matrix("dL/dH^(1)", results["manual_grads"]["dL_dH1"])
    _print_matrix("dL/dW^(0) [Rumus Manual]", results["manual_grads"]["dL_dW0"])
    _print_matrix("dL/dW^(0) [PyG Autograd]", results["grad_w0_autograd"])

    # Latihan 4
    print("\n" + "-" * 72)
    print("LATIHAN 4: TAMBAH NODE 5 BERFITUR [2, 1] TERHUBUNG KE NODE 2 (5x5)")
    print("-" * 72)
    mats_n5 = results["mats_n5"]
    _print_matrix("Adjacency A (5x5)", mats_n5["A"], decimals=0)
    _print_matrix("Degree D_tilde (5x5)", mats_n5["D_tilde"], decimals=0)
    _print_matrix("Normalized Adjacency A_hat (5x5)", mats_n5["A_hat_sym"])

    # Simulasi multi-epoch
    print("\n" + "-" * 72)
    print("SIMULASI PELATIHAN MULTI-EPOCH (100 EPOCH)")
    print("-" * 72)
    training = run_training_comparison(epochs=100)
    for name, hist in training.items():
        print(
            f"{name:4s} (lr={hist.lr}): Loss {hist.losses[0]:.4f} -> {hist.losses[-1]:.4f} | "
            f"P(A) akhir = {[round(float(v), 4) for v in hist.probs_a[-1]]}"
        )

    # Visualisasi PNG
    out_paths = generate_all_visualizations(results, training, out_dir=Path(__file__).parent / "outputs")
    print("\n" + "=" * 72)
    print("VISUALISASI BERHASIL DISIMPAN:")
    for p in out_paths:
        print(f"  - {p}")
    print("SEMUA ASERSI VERIFIKASI TERHADAP KUNCI PDF LOLOS.")
    print("=" * 72)


if __name__ == "__main__":
    main()
