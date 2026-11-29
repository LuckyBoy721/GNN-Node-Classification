# Replikasi & Visualisasi GCN 2 Lapis untuk Node Classification

Proyek ini mereplikasi seluruh perhitungan manual pada [GNN Node Classification.pdf](GNN%20Node%20Classification.pdf) beserta keempat soal latihannya menggunakan **PyTorch**, **PyTorch Geometric** (`GCNConv`, `SimpleConv`, `gcn_norm`), **NetworkX**, dan **Matplotlib**.

---

## Struktur Proyek & Cara Menjalankan

```text
.
├── GNN Node Classification.pdf   # Dokumen tutorial & 4 soal latihan
├── Jawaban_Latihan_GNN.md        # Pembahasan matematis langkah demi langkah Latihan 1-4
├── pyproject.toml                # Konfigurasi dependensi (uv + PyTorch CPU)
├── gcn_replication.py            # Model PyG, verifikasi gradien, Latihan 1-4, & training
├── visualize.py                  # Generator 5 gambar analisis (300 DPI)
├── main.py                       # Script utama (verifikasi terminal + simpan PNG)
└── outputs/                      # Hasil visualisasi PNG
    ├── 01_graph_and_predictions.png
    ├── 02_matrices_and_normalization.png
    ├── 03_graph_structure_impact.png
    ├── 04_representation_space.png
    └── 05_training_curves.png
```

Jalankan dari direktori proyek:

```bash
uv sync
.venv/bin/python main.py
```

---

## Ringkasan Hasil Numerik

| Eksperimen / Tahap | Hasil Output Program | Kesesuaian dengan Kunci PDF |
| :--- | :--- | :--- |
| **Forward Pass Awal (Simetris)** | $P(A) = [0.5707,\ 0.5707,\ 0.3295,\ 0.1649]$ | Cocok persis (`atol=1e-4`) |
| **Prediksi Awal** | Node 1 & 2: **A**, Node 3 & 4: **B** | Cocok persis |
| **Loss Awal ($V_L = \{1, 4\}$)** | $\mathcal{L} = 0.3706$ | Cocok persis |
| **1 Langkah Update $W^{(1)}$ saja ($\eta=0.5$)** | $\mathcal{L}: 0.3706 \to 0.3658$ | Cocok persis (`0.3658`) |
| **1 Langkah Update $W^{(0)}$ & $W^{(1)}$ ($\eta=0.5$)** | $\mathcal{L}: 0.3706 \to 0.3103$ | Penurunan loss lebih besar |
| **Latihan 1 (Normalisasi Baris)** | $P(A) = [0.5690,\ 0.5690,\ 0.3678,\ 0.1480]$ | Cocok persis (`0.5690; 0.5690; 0.3678; 0.1480`) |
| **Latihan 2 (Hapus Edge $e_4$)** | Node 3 menjadi **Kelas A**, $P(A) = 0.6608$ | Cocok persis (`0.6608`) |
| **Latihan 3 ($\partial\mathcal{L}/\partial W^{(0)}$)** | $\begin{bmatrix} -0.2862 & 0.0568 \\ -0.1780 & -0.0299 \end{bmatrix}$ | Selisih autograd vs manual $< 10^{-5}$ |
| **Latihan 4 (Tambah Node 5, $5 \times 5$)** | $\tilde{D} = \operatorname{diag}(3, 4, 4, 2, 2)$, $\hat{A}$ simetris $5 \times 5$ | Terverifikasi otomatis |
| **Training 100 Epoch: SGD ($\text{lr}=0.5$)** | Loss $0.3706 \to 0.0053$, $P(A) = [0.9951,\ 0.9951,\ 0.6899,\ 0.0056]$ | Konvergen penuh pada node latih |
| **Training 100 Epoch: Adam ($\text{lr}=0.01$)** | Loss $0.3706 \to 0.0201$, $P(A) = [0.9736,\ 0.9736,\ 0.4973,\ 0.0133]$ | Konvergen halus tanpa osilasi |

---

## Kesimpulan & Insight Utama

### 1. Kesetaraan Struktural (*Structural Equivalence*) Menghapus Perbedaan Fitur Pribadi
Meskipun Node 1 memiliki fitur awal $[2, 0]$ dan Node 2 memiliki fitur $[1, 1]$, keduanya bertetangga dengan himpunan node yang sama ($\{1, 2, 3\}$ termasuk *self-loop*) dan berderajat sama ($\tilde{D}_{11} = \tilde{D}_{22} = 3$). Pada `02_matrices_and_normalization.png` dan `04_representation_space.png` (Panel 2), terlihat jelas bahwa setelah satu kali agregasi $\hat{A}X = [1.0000,\ 0.6220]$, kedua titik tersebut **berhimpit tepat di satu koordinat** pada $H^{(1)} = [0.3780,\ 0.0000]$ dan memiliki probabilitas identik ($0.5707$) hingga akhir pelatihan (`0.9951` pada SGD maupun `0.9736` pada Adam).

**Insight:** Ini membuktikan secara empiris keterbatasan arsitektur GCN standar (*Kipf & Welling*): karena fitur diri sendiri dan tetangga dijumlahkan menggunakan matriks bobot tunggal $W^{(l)}$, dua node yang setara secara struktural tidak dapat dibedakan oleh model. Arsitektur seperti GraphSAGE (memisahkan transformasi *self* dan *neighbor*) atau GIN diperlukan jika identitas fitur lokal harus dipertahankan.

### 2. Struktur Graf Dapat Mengalahkan Fitur Lokal (Latihan 2)
Node 3 memiliki fitur awal $[0, 1]$ (murni minat musik, tidak ada skor olahraga). Pada graf awal, Node 3 diprediksi **Kelas B** ($P(A) = 0.3295$) karena terhubung ke Node 4 yang berfitur musik kuat $[0, 2]$ dan berderajat rendah ($\tilde{D}_{44}=2$), sehingga bobot pengiriman pesan $\hat{A}_{34} = 0.3536$ lebih besar daripada bobot dari Node 1 atau Node 2 ($0.2887$).

Namun pada **Latihan 2** (`03_graph_structure_impact.png` Panel B), begitu edge $e_4$ ($3\text{–}4$) dihapus:
- Node 4 menjadi terisolasi dengan keyakinan sangat tinggi di Kelas B ($P(B) = 0.9820$).
- Node 3 hanya menerima pesan dari $\{1, 2, 3\}$ dan langsung **berpindah ke Kelas A** dengan $P(A) = 0.6608$.

**Insight:** Pada GNN berbasis *message passing*, prediksi sebuah node sangat ditentukan oleh topologi ketetanggaannya. Perubahan satu edge jembatan ($e_4$) sudah cukup membalikkan klasifikasi node meski fitur intrinsiknya tidak berubah sama sekali.

### 3. Normalisasi Simetris vs Normalisasi Baris Mengubah Pengaruh Node Berderajat Kecil (Latihan 1)
Pada `02_matrices_and_normalization.png` (baris bawah), perbandingan antara $\hat{A}_{\text{sym}} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ dan $\hat{A}_{\text{row}} = \tilde{D}^{-1}\tilde{A}$ menunjukkan:
- Pada normalisasi baris, Node 3 membagi bobot secara rata ($0.25$) ke keempat node $\{1, 2, 3, 4\}$, sehingga pengaruh Node 4 melemah dibanding bobot simetris ($0.25$ vs $0.3536$). Akibatnya $P_3(A)$ naik dari $0.3295$ menjadi $0.3678$.
- Sebaliknya, Node 4 menjadi sedikit lebih yakin di Kelas B ($P_4(A)$ turun dari $0.1649$ menjadi $0.1480$) karena menerima bobot lebih kecil dari Node 3 yang sudah tercampur fitur olahraga.

**Insight:** Normalisasi simetris memberi penalti berbasis derajat pengirim *dan* penerima ($\sqrt{\tilde{D}_{ii}\tilde{D}_{jj}}$), sedangkan normalisasi baris hanya menormalkan berdasarkan derajat penerima ($\tilde{D}_{ii}$). Pemilihan skema normalisasi memengaruhi seberapa kuat node berderajat rendah memengaruhi tetangganya yang berderajat tinggi.

### 4. Penambahan Satu Node Tetangga Memecah Simetri Graf (Latihan 4)
Ketika Node 5 berfitur $[2, 1]$ ditambahkan dan dihubungkan hanya ke Node 2 (`03_graph_structure_impact.png` Panel C & D), derajat $\tilde{D}_{22}$ naik dari $3$ menjadi $4$. Akibatnya, baris 1 (`[0.3333, 0.2887, 0.2887, 0, 0]`) dan baris 2 (`[0.2887, 0.2500, 0.2500, 0, 0.3536]`) pada $\hat{A}$ tidak lagi sama.

**Insight:** Menambah satu koneksi lokal langsung mematahkan *structural equivalence* antara Node 1 dan Node 2, sehingga representasi keduanya dapat kembali terdiferensiasi setelah agregasi.

### 5. Dinamika Pelatihan 100 Epoch: Prediksi Node 3 Berbalik & Lonjakan Gradien ReLU
Dari grafik `05_training_curves.png`, terdapat dua temuan menarik selama pelatihan 100 epoch dari bobot awal tutorial:
1. **Pergeseran Prediksi Node 3 pada SGD ($\text{lr}=0.5$):** Pada epoch 0, Node 3 berada di Kelas B ($P(A) = 0.3295$). Namun pada **epoch ke-4**, $P_3(A)$ melewati ambang batas $0.5$ (mencapai $0.5370$) dan terus naik hingga $0.6899$ pada epoch ke-100. Penyebabnya: selama bobot terlatih untuk memaksimalkan skor Kelas A pada Node 1 dan Kelas B pada Node 4, pengaruh gabungan dua tetangga di sisi $\{1, 2\}$ (yang berhimpit kuat ke Kelas A) menjadi lebih dominan daripada tarikan tunggal Node 4, sekaligus karena Node 3 tidak termasuk dalam *loss* ($V_L = \{1, 4\}$).
2. **Perbandingan SGD ($\text{lr}=0.5$) vs Adam ($\text{lr}=0.01$):**
   - `SGD (lr=0.5)` menurunkan loss lebih jauh (`0.3706 -> 0.0053`) karena *learning rate* yang besar, namun memperlihatkan riak/osilasi kecil pada norma gradien di akhir training.
   - `Adam (lr=0.01)` menghasilkan kurva loss yang halus (`0.3706 -> 0.0201`), dengan **lonjakan norma gradien $\|\nabla W^{(0)}\|_F$ di epoch ke-19 (`0.3772`)** saat aktivasi ReLU mengalami perubahan unit aktif, dan pada epoch ke-100 menempatkan Node 3 tepat di sekitar batas keputusan ($P(A) = 0.4973$).

### 6. Validasi Implementasi PyTorch Geometric vs Rumus Manual
- `GCNConv(..., bias=False)` di PyTorch Geometric terbukti secara numerik identik (`atol=1e-6`) dengan perkalian matriks manual $(\hat{A} X) W^{(0)}$ dan $(\hat{A} H^{(1)}) W^{(1)}$, karena `gcn_norm` menghasilkan matriks $\hat{A}$ yang sama persis dan perkalian matriks bersifat asosiatif.
- Gradien *autograd* PyTorch (`.backward()`) pada $W^{(0)}$ dan $W^{(1)}$ cocok persis (`atol=1e-5`) dengan turunan berantai manual di Bagian 10.3 dan Latihan 3.

---

## Galeri Visualisasi

| Gambar | Fokus Analisis |
| :--- | :--- |
| ![Graf dan Prediksi](outputs/01_graph_and_predictions.png) | Graf awal, hasil prediksi GCN 2 lapis, dan distribusi probabilitas per node |
| ![Matriks dan Normalisasi](outputs/02_matrices_and_normalization.png) | Alur heatmap $\hat{A}_{\text{sym}} \to \hat{A}X \to H^{(1)} \to Z \to P$ dan perbandingan dengan normalisasi baris (Latihan 1) |
| ![Dampak Struktur Graf](outputs/03_graph_structure_impact.png) | Efek penghapusan edge $e_4$ (Latihan 2) dan penambahan Node 5 pada matriks $\hat{A}$ $5\times 5$ (Latihan 4) |
| ![Ruang Representasi](outputs/04_representation_space.png) | Transformasi koordinat 2D node dari $X$ ke $H^{(1)}$ (Node 1 & 2 menyatu) hingga batas keputusan pada ruang logit $Z$ |
| ![Kurva Training](outputs/05_training_curves.png) | Perbandingan loss, evolusi $P(A)$ tiap node, dan norma gradien SGD vs Adam selama 100 epoch |
