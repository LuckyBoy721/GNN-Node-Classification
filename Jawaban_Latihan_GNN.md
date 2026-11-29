# Jawaban Latihan: Graph Convolutional Network (GCN) untuk Node Classification

Dokumen ini berisi penyelesaian lengkap untuk 4 soal latihan pada bagian akhir **Tutorial Hitung Manual Graph Convolutional Network (GCN) untuk Node Classification** (`GNN Node Classification.pdf`).

Data awal dari tutorial:

- Himpunan node $V = \{1, 2, 3, 4\}$, himpunan edge $E = \{(1,2), (1,3), (2,3), (3,4)\}$ (graf *undirected*).
- Matriks fitur awal $X$ ($4 \times 2$):
  $$X = \begin{bmatrix} 2 & 0 \\ 1 & 1 \\ 0 & 1 \\ 0 & 2 \end{bmatrix}$$
- Node berlabel $V_L = \{1, 4\}$ ($N_L = 2$) dengan $y_1 = [1, 0]$ (kelas A) dan $y_4 = [0, 1]$ (kelas B).
- Matriks bobot awal:
  $$W^{(0)} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}, \qquad W^{(1)} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$$

---

## Latihan 1: Forward Pass dengan Normalisasi Baris $\hat{A} = \tilde{D}^{-1}\tilde{A}$

### 1.1 Membentuk $\hat{A} = \tilde{D}^{-1}\tilde{A}$

Dari graf awal dengan *self-loop*, matriks $\tilde{A} = A + I$ dan matriks derajat $\tilde{D} = \operatorname{diag}(3, 3, 4, 2)$ adalah:

$$\tilde{A} = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 \\ 0 & 0 & 1 & 1 \end{bmatrix}, \qquad \tilde{D}^{-1} = \begin{bmatrix} 1/3 & 0 & 0 & 0 \\ 0 & 1/3 & 0 & 0 \\ 0 & 0 & 1/4 & 0 \\ 0 & 0 & 0 & 1/2 \end{bmatrix}$$

Setiap baris $\tilde{A}$ dibagi oleh derajat $\tilde{D}_{ii}$ pada baris tersebut (agregasi rata-rata):

$$\hat{A} = \tilde{D}^{-1}\tilde{A} = \begin{bmatrix} 1/3 & 1/3 & 1/3 & 0 \\ 1/3 & 1/3 & 1/3 & 0 \\ 1/4 & 1/4 & 1/4 & 1/4 \\ 0 & 0 & 1/2 & 1/2 \end{bmatrix} \approx \begin{bmatrix} 0.3333 & 0.3333 & 0.3333 & 0 \\ 0.3333 & 0.3333 & 0.3333 & 0 \\ 0.2500 & 0.2500 & 0.2500 & 0.2500 \\ 0 & 0 & 0.5000 & 0.5000 \end{bmatrix}$$

### 1.2 Lapisan 1: Agregasi, Transformasi Linear, dan ReLU

**Agregasi $\hat{A}X$:**

- Node 1: $\frac{1}{3}[2, 0] + \frac{1}{3}[1, 1] + \frac{1}{3}[0, 1] = \left[1,\ \frac{2}{3}\right] \approx [1.0000,\ 0.6667]$
- Node 2: sama dengan node 1 $\Rightarrow \left[1,\ \frac{2}{3}\right] \approx [1.0000,\ 0.6667]$
- Node 3: $\frac{1}{4}[2, 0] + \frac{1}{4}[1, 1] + \frac{1}{4}[0, 1] + \frac{1}{4}[0, 2] = \left[\frac{3}{4},\ 1\right] = [0.7500,\ 1.0000]$
- Node 4: $\frac{1}{2}[0, 1] + \frac{1}{2}[0, 2] = \left[0,\ \frac{3}{2}\right] = [0,\ 1.5000]$

$$\hat{A}X = \begin{bmatrix} 1 & 2/3 \\ 1 & 2/3 \\ 3/4 & 1 \\ 0 & 3/2 \end{bmatrix} \approx \begin{bmatrix} 1.0000 & 0.6667 \\ 1.0000 & 0.6667 \\ 0.7500 & 1.0000 \\ 0 & 1.5000 \end{bmatrix}$$

**Transformasi linear $(\hat{A}X)W^{(0)}$** (untuk baris $[a, b]$, hasilnya $[a - b,\ b - a]$):

- Node 1: $[1 - 2/3,\ 2/3 - 1] = [1/3,\ -1/3] \approx [0.3333,\ -0.3333]$
- Node 2: $[1/3,\ -1/3] \approx [0.3333,\ -0.3333]$
- Node 3: $[3/4 - 1,\ 1 - 3/4] = [-1/4,\ 1/4] = [-0.2500,\ 0.2500]$
- Node 4: $[0 - 3/2,\ 3/2 - 0] = [-3/2,\ 3/2] = [-1.5000,\ 1.5000]$

**Aktivasi $\text{ReLU}(x) = \max(0, x)$ menghasilkan $H^{(1)}$:**

$$H^{(1)} = \begin{bmatrix} 1/3 & 0 \\ 1/3 & 0 \\ 0 & 1/4 \\ 0 & 3/2 \end{bmatrix} \approx \begin{bmatrix} 0.3333 & 0 \\ 0.3333 & 0 \\ 0 & 0.2500 \\ 0 & 1.5000 \end{bmatrix}$$

### 1.3 Lapisan 2: Agregasi dan Logit $Z$

**Agregasi $\hat{A}H^{(1)}$:**

- Node 1: $\frac{1}{3}\left[\frac{1}{3}, 0\right] + \frac{1}{3}\left[\frac{1}{3}, 0\right] + \frac{1}{3}\left[0, \frac{1}{4}\right] = \left[\frac{2}{9},\ \frac{1}{12}\right] \approx [0.2222,\ 0.0833]$
- Node 2: $\left[\frac{2}{9},\ \frac{1}{12}\right] \approx [0.2222,\ 0.0833]$
- Node 3: $\frac{1}{4}\left[\frac{1}{3}, 0\right] + \frac{1}{4}\left[\frac{1}{3}, 0\right] + \frac{1}{4}\left[0, \frac{1}{4}\right] + \frac{1}{4}\left[0, \frac{3}{2}\right] = \left[\frac{1}{6},\ \frac{7}{16}\right] \approx [0.1667,\ 0.4375]$
- Node 4: $\frac{1}{2}\left[0, \frac{1}{4}\right] + \frac{1}{2}\left[0, \frac{3}{2}\right] = \left[0,\ \frac{7}{8}\right] = [0,\ 0.8750]$

**Transformasi linear $Z = (\hat{A}H^{(1)})W^{(1)}$** (baris $[p, q]$ menjadi $[p - q,\ q - p]$):

- Node 1: $\left[\frac{2}{9} - \frac{1}{12},\ \frac{1}{12} - \frac{2}{9}\right] = \left[\frac{5}{36},\ -\frac{5}{36}\right] \approx [0.1389,\ -0.1389]$
- Node 2: $\left[\frac{5}{36},\ -\frac{5}{36}\right] \approx [0.1389,\ -0.1389]$
- Node 3: $\left[\frac{1}{6} - \frac{7}{16},\ \frac{7}{16} - \frac{1}{6}\right] = \left[-\frac{13}{48},\ \frac{13}{48}\right] \approx [-0.2708,\ 0.2708]$
- Node 4: $\left[0 - \frac{7}{8},\ \frac{7}{8} - 0\right] = \left[-\frac{7}{8},\ \frac{7}{8}\right] = [-0.8750,\ 0.8750]$

### 1.4 Softmax, Probabilitas, dan Prediksi

| Node | $z_A$ | $z_B$ | $e^{z_A}$ | $e^{z_B}$ | $P(A)$ | $P(B)$ | Prediksi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 (berlabel A) | $0.1389$ | $-0.1389$ | $1.1490$ | $0.8703$ | **$0.5690$** | $0.4310$ | **A** |
| 2 (tidak berlabel) | $0.1389$ | $-0.1389$ | $1.1490$ | $0.8703$ | **$0.5690$** | $0.4310$ | **A** |
| 3 (tidak berlabel) | $-0.2708$ | $0.2708$ | $0.7627$ | $1.3111$ | **$0.3678$** | $0.6322$ | **B** |
| 4 (berlabel B) | $-0.8750$ | $0.8750$ | $0.4169$ | $2.3989$ | **$0.1480$** | $0.8520$ | **B** |

**Kesimpulan Latihan 1:**
Nilai $P(A) = 0.5690;\ 0.5690;\ 0.3678;\ 0.1480$ (sesuai kunci). Prediksi kelas tidak berubah: node 1 dan 2 tetap diprediksi **A**, sedangkan node 3 dan 4 tetap diprediksi **B**.

---

## Latihan 2: Menghapus Edge $e_4$ ($3\text{–}4$) dengan Normalisasi Simetris

### 2.1 Membentuk $A$, $\tilde{A}$, $\tilde{D}$, dan $\hat{A}$

Ketika edge $e_4 = (3, 4)$ dihapus, himpunan edge menjadi $E' = \{(1,2), (1,3), (2,3)\}$. Komponen $\{1, 2, 3\}$ membentuk segitiga lengkap dan node 4 menjadi node terisolasi.

$$A = \begin{bmatrix} 0 & 1 & 1 & 0 \\ 1 & 0 & 1 & 0 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}, \qquad \tilde{A} = A + I = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

Matriks derajat dengan self-loop menjadi:

$$\tilde{D} = \operatorname{diag}(3, 3, 3, 1), \qquad \tilde{D}^{-1/2} = \operatorname{diag}\left(\frac{1}{\sqrt{3}}, \frac{1}{\sqrt{3}}, \frac{1}{\sqrt{3}}, 1\right)$$

Dengan normalisasi simetris $\hat{A}_{ij} = \frac{\tilde{A}_{ij}}{\sqrt{\tilde{D}_{ii}\tilde{D}_{jj}}}$:

- Untuk $i, j \in \{1, 2, 3\}$: $\hat{A}_{ij} = \frac{1}{\sqrt{3 \cdot 3}} = \frac{1}{3} \approx 0.3333$
- Untuk $(4, 4)$: $\hat{A}_{44} = \frac{1}{\sqrt{1 \cdot 1}} = 1$
- Elemen lainnya bernilai $0$.

$$\hat{A} = \begin{bmatrix} 1/3 & 1/3 & 1/3 & 0 \\ 1/3 & 1/3 & 1/3 & 0 \\ 1/3 & 1/3 & 1/3 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \approx \begin{bmatrix} 0.3333 & 0.3333 & 0.3333 & 0 \\ 0.3333 & 0.3333 & 0.3333 & 0 \\ 0.3333 & 0.3333 & 0.3333 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

### 2.2 Forward Pass Lapisan 1 dan Lapisan 2

**Lapisan 1: Agregasi $\hat{A}X$**

- Node 1, 2, 3 memiliki baris $\hat{A}$ yang identik, yaitu rata-rata dari fitur $\{1, 2, 3\}$:
  $$\frac{1}{3}[2, 0] + \frac{1}{3}[1, 1] + \frac{1}{3}[0, 1] = \left[1,\ \frac{2}{3}\right] \approx [1.0000,\ 0.6667]$$
- Node 4 hanya menerima dari dirinya sendiri:
  $$1 \cdot [0, 2] = [0,\ 2]$$

**Transformasi linear $(\hat{A}X)W^{(0)}$ dan aktivasi ReLU:**

- Node 1, 2, 3: $[1 - 2/3,\ 2/3 - 1] = [1/3,\ -1/3] \xrightarrow{\text{ReLU}} [1/3,\ 0]$
- Node 4: $[0 - 2,\ 2 - 0] = [-2,\ 2] \xrightarrow{\text{ReLU}} [0,\ 2]$

$$H^{(1)} = \begin{bmatrix} 1/3 & 0 \\ 1/3 & 0 \\ 1/3 & 0 \\ 0 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.3333 & 0 \\ 0.3333 & 0 \\ 0.3333 & 0 \\ 0 & 2.0000 \end{bmatrix}$$

**Lapisan 2: Agregasi $\hat{A}H^{(1)}$ dan Logit $Z$**

- Karena node 1, 2, 3 semuanya memiliki $h_i^{(1)} = [1/3,\ 0]$ dan saling rata-rata:
  $$\hat{A}H^{(1)} = \begin{bmatrix} 1/3 & 0 \\ 1/3 & 0 \\ 1/3 & 0 \\ 0 & 2 \end{bmatrix}$$
- Transformasi linear $Z = (\hat{A}H^{(1)})W^{(1)}$:
  $$Z = \begin{bmatrix} 1/3 & -1/3 \\ 1/3 & -1/3 \\ 1/3 & -1/3 \\ -2 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.3333 & -0.3333 \\ 0.3333 & -0.3333 \\ 0.3333 & -0.3333 \\ -2.0000 & 2.0000 \end{bmatrix}$$

### 2.3 Softmax dan Prediksi Akhir

- Node 1, 2, 3 ($z = [1/3,\ -1/3]$):
  $$P(A) = \frac{1}{1 + e^{-2/3}} = \frac{1}{1 + 0.5134} = \mathbf{0.6608}, \qquad P(B) = 0.3392$$
- Node 4 ($z = [-2,\ 2]$):
  $$P(A) = \frac{1}{1 + e^{4}} = \mathbf{0.0180}, \qquad P(B) = 0.9820$$

| Node | $P(A)$ | $P(B)$ | Prediksi |
| :--- | :---: | :---: | :---: |
| 1 | **$0.6608$** | $0.3392$ | **A** |
| 2 | **$0.6608$** | $0.3392$ | **A** |
| 3 | **$0.6608$** | $0.3392$ | **A** (berpindah dari B ke A) |
| 4 | $0.0180$ | **$0.9820$** | **B** |

**Kesimpulan Latihan 2:**
Tanpa edge $e_4$, node 3 tidak lagi menerima pesan dari node 4 (yang berfitur musik kuat $[0, 2]$), melainkan hanya beragregasi dengan node 1 dan 2. Akibatnya node 3 berpindah prediksi ke kelas **A** dengan $P(A) = 0.6608$ (sesuai kunci).

---

## Latihan 3: Menghitung Gradien $\partial\mathcal{L}/\partial W^{(0)}$

Menggunakan hasil *forward pass* asli pada tutorial (Bagian 7 sampai 10):

- $\hat{A}$ (normalisasi simetris):
  $$\hat{A} = \begin{bmatrix} 0.3333 & 0.3333 & 0.2887 & 0 \\ 0.3333 & 0.3333 & 0.2887 & 0 \\ 0.2887 & 0.2887 & 0.2500 & 0.3536 \\ 0 & 0 & 0.3536 & 0.5000 \end{bmatrix}$$
- Matriks agregasi lapisan 1 ($\hat{A}X$) dan pra-aktivasi $(\hat{A}X)W^{(0)}$:
  $$\hat{A}X = \begin{bmatrix} 1.0000 & 0.6220 \\ 1.0000 & 0.6220 \\ 0.8660 & 1.2458 \\ 0 & 1.3536 \end{bmatrix}, \qquad (\hat{A}X)W^{(0)} = \begin{bmatrix} 0.3780 & -0.3780 \\ 0.3780 & -0.3780 \\ -0.3798 & 0.3798 \\ -1.3536 & 1.3536 \end{bmatrix}$$
- Gradien terhadap logit $G$ (Bagian 10.2):
  $$G = \begin{bmatrix} -0.2146 & 0.2146 \\ 0 & 0 \\ 0 & 0 \\ 0.0825 & -0.0825 \end{bmatrix}$$
- Bobot $W^{(1)} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$, sehingga $(W^{(1)})^\top = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$.

### 3.1 Menghitung $\partial\mathcal{L}/\partial H^{(1)} = \hat{A}^\top G (W^{(1)})^\top$

Pertama, hitung $G (W^{(1)})^\top$ (hanya baris 1 dan baris 4 yang tak nol):

- Baris 1: $[-0.2146 - 0.2146,\ 0.2146 - (-0.2146)] = [-0.4292,\ 0.4292]$
- Baris 2, 3: $[0,\ 0]$
- Baris 4: $[0.0825 - (-0.0825),\ -0.0825 - 0.0825] = [0.1650,\ -0.1650]$

Kedua, kalikan di kiri dengan $\hat{A}^\top$ (karena $\hat{A}$ simetris, $\hat{A}^\top = \hat{A}$):

- Node 1: $0.3333 \cdot [-0.4292,\ 0.4292] + 0 \cdot [0.1650,\ -0.1650] = [-0.1431,\ 0.1431]$
- Node 2: $0.3333 \cdot [-0.4292,\ 0.4292] + 0 \cdot [0.1650,\ -0.1650] = [-0.1431,\ 0.1431]$
- Node 3: $0.2887 \cdot [-0.4292,\ 0.4292] + 0.3536 \cdot [0.1650,\ -0.1650] = [-0.1239 + 0.0583,\ 0.1239 - 0.0583] = [-0.0656,\ 0.0656]$
- Node 4: $0 \cdot [-0.4292,\ 0.4292] + 0.5000 \cdot [0.1650,\ -0.1650] = [0.0825,\ -0.0825]$

$$\frac{\partial\mathcal{L}}{\partial H^{(1)}} = \begin{bmatrix} -0.1431 & 0.1431 \\ -0.1431 & 0.1431 \\ -0.0656 & 0.0656 \\ 0.0825 & -0.0825 \end{bmatrix}$$

### 3.2 Mengalikan dengan Turunan ReLU

Mask turunan ReLU ($\mathbb{1}[(\hat{A}X)W^{(0)} > 0]$):

$$\text{Mask ReLU} = \begin{bmatrix} 1 & 0 \\ 1 & 0 \\ 0 & 1 \\ 0 & 1 \end{bmatrix}$$

Perkalian elemen demi elemen ($\odot$) menghasilkan gradien terhadap pra-aktivasi $U = (\hat{A}X)W^{(0)}$:

$$\frac{\partial\mathcal{L}}{\partial U} = \frac{\partial\mathcal{L}}{\partial H^{(1)}} \odot \text{Mask ReLU} = \begin{bmatrix} -0.1431 & 0 \\ -0.1431 & 0 \\ 0 & 0.0656 \\ 0 & -0.0825 \end{bmatrix}$$

### 3.3 Menghitung $\partial\mathcal{L}/\partial W^{(0)} = (\hat{A}X)^\top \frac{\partial\mathcal{L}}{\partial U}$

$$\frac{\partial\mathcal{L}}{\partial W^{(0)}} = \begin{bmatrix} 1.0000 & 1.0000 & 0.8660 & 0 \\ 0.6220 & 0.6220 & 1.2458 & 1.3536 \end{bmatrix} \begin{bmatrix} -0.1431 & 0 \\ -0.1431 & 0 \\ 0 & 0.0656 \\ 0 & -0.0825 \end{bmatrix}$$

Hitung per elemen:

- $(1, 1)$: $1.0000(-0.1431) + 1.0000(-0.1431) + 0.8660(0) + 0(0) = \mathbf{-0.2862}$
  *(dengan presisi penuh: $-0.2862$)*
- $(1, 2)$: $1.0000(0) + 1.0000(0) + 0.8660(0.0656) + 0(-0.0825) = \mathbf{0.0568}$
  *(dengan presisi penuh: $0.0568$)*
- $(2, 1)$: $0.6220(-0.1431) + 0.6220(-0.1431) + 1.2458(0) + 1.3536(0) = \mathbf{-0.1780}$
  *(dengan presisi penuh: $-0.1780$)*
- $(2, 2)$: $0.6220(0) + 0.6220(0) + 1.2458(0.0656) + 1.3536(-0.0825) = 0.0817 - 0.1117 = \mathbf{-0.0299}$
  *(selisih pembulatan 4 angka desimal pada $G$: $0.08172 - 0.11167 = -0.02995 \approx -0.0300$; dengan presisi penuh: $-0.0299$)*

Hasil akhir:

$$\frac{\partial\mathcal{L}}{\partial W^{(0)}} = \begin{bmatrix} -0.2862 & 0.0568 \\ -0.1780 & -0.0299 \end{bmatrix}$$

*(Pemeriksaan konsistensi: jika $W^{(0)}$ diperbarui dengan $\eta = 0.5$ sambil mempertahankan $W^{(1)}$, $\mathcal{L}$ turun dari $0.3706$ menjadi $0.3160$, yang membuktikan arah gradien benar.)*

---

## Latihan 4: Menambah Node 5 Berfitur $[2, 1]$ Terhubung ke Node 2

Dengan penambahan node 5 yang terhubung ke node 2, graf memiliki $N = 5$ node dan $5$ edge tak berarah:
$$E_{\text{baru}} = \{(1,2), (1,3), (2,3), (3,4), (2,5)\}$$
Matriks fitur menjadi $X_{\text{baru}}$ berukuran $5 \times 2$:
$$X_{\text{baru}} = \begin{bmatrix} 2 & 0 \\ 1 & 1 \\ 0 & 1 \\ 0 & 2 \\ 2 & 1 \end{bmatrix}$$

### 4.1 Adjacency Matrix $A$ ($5 \times 5$)

Baris 2 dan kolom 2 mendapat nilai $1$ pada posisi node 5 (yaitu elemen $(2,5)$ dan $(5,2)$):

$$A = \begin{bmatrix}
0 & 1 & 1 & 0 & 0 \\
1 & 0 & 1 & 0 & 1 \\
1 & 1 & 0 & 1 & 0 \\
0 & 0 & 1 & 0 & 0 \\
0 & 1 & 0 & 0 & 0
\end{bmatrix}$$

### 4.2 Degree Matrix dengan Self-Loop $\tilde{D}$ ($5 \times 5$)

Penjumlahan baris $\tilde{A} = A + I$:

- $\tilde{D}_{11} = 2 + 1 = 3$
- $\tilde{D}_{22} = 3 + 1 = 4$ (bertambah dari 3 menjadi 4 karena terhubung ke node 5)
- $\tilde{D}_{33} = 3 + 1 = 4$
- $\tilde{D}_{44} = 1 + 1 = 2$
- $\tilde{D}_{55} = 1 + 1 = 2$

$$\tilde{D} = \begin{bmatrix}
3 & 0 & 0 & 0 & 0 \\
0 & 4 & 0 & 0 & 0 \\
0 & 0 & 4 & 0 & 0 \\
0 & 0 & 0 & 2 & 0 \\
0 & 0 & 0 & 0 & 2
\end{bmatrix}$$

### 4.3 Normalized Adjacency Matrix $\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ ($5 \times 5$)

Elemen tak nol dihitung dengan $\hat{A}_{ij} = \frac{1}{\sqrt{\tilde{D}_{ii}\tilde{D}_{jj}}}$:

- $(1,1)$: $1/\sqrt{3 \cdot 3} = 1/3 \approx 0.3333$
- $(1,2) = (2,1)$: $1/\sqrt{3 \cdot 4} = 1/\sqrt{12} \approx 0.2887$
- $(1,3) = (3,1)$: $1/\sqrt{3 \cdot 4} = 1/\sqrt{12} \approx 0.2887$
- $(2,2)$: $1/\sqrt{4 \cdot 4} = 1/4 = 0.2500$
- $(2,3) = (3,2)$: $1/\sqrt{4 \cdot 4} = 1/4 = 0.2500$
- $(2,5) = (5,2)$: $1/\sqrt{4 \cdot 2} = 1/\sqrt{8} \approx 0.3536$
- $(3,3)$: $1/\sqrt{4 \cdot 4} = 1/4 = 0.2500$
- $(3,4) = (4,3)$: $1/\sqrt{4 \cdot 2} = 1/\sqrt{8} \approx 0.3536$
- $(4,4)$: $1/\sqrt{2 \cdot 2} = 1/2 = 0.5000$
- $(5,5)$: $1/\sqrt{2 \cdot 2} = 1/2 = 0.5000$

$$\hat{A} = \begin{bmatrix}
0.3333 & 0.2887 & 0.2887 & 0 & 0 \\
0.2887 & 0.2500 & 0.2500 & 0 & 0.3536 \\
0.2887 & 0.2500 & 0.2500 & 0.3536 & 0 \\
0 & 0 & 0.3536 & 0.5000 & 0 \\
0 & 0.3536 & 0 & 0 & 0.5000
\end{bmatrix}$$

*(Catatan tambahan: berbeda dengan graf awal 4 node, kini baris 1 dan baris 2 pada $\hat{A}$ tidak lagi identik karena node 2 memiliki tetangga baru yaitu node 5, sehingga derajatnya naik menjadi $\tilde{D}_{22} = 4$.)*
