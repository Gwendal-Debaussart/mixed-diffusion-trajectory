# 🔀 Mixed-Diffusion Trajectories

This file contains the instructions and information about the Mixed-Diffusion Trajectories project.

## 🤓 Instructions

``mixed_diffusion.ipynb`` is a Jupyter notebook that contains the code for generating mixed-diffusion trajectories and visualizing the results. To run the notebook, ensure you have the required dependencies installed and follow the steps outlined in the notebook. This notebook serves as a guide for understanding the implementation and results.

### 📩 Installation
To install the required dependencies, you can use the following command:

```bash
pip install -r requirements.txt
```

### 📄 Paper Results

The scripts ``clustering_benchmark.py`` and ``sensitivity_analysis.py`` can be executed to reproduce the results presented in the paper. Each script contains comments that explain how to run them and what parameters can be adjusted, please refer to those.

Results showcased in the paper are available in the ``tables/`` directory.
- ``clustering_benchmark_raw/`` contains the raw data obtained from running ``clustering_benchmark.py`` (i.e each run for each method, and each clustering score).
- ``benchmark_results/`` contains the processed results used to generate the tables in the paper.
- ``sensitivity_analysis/`` contains the results from running ``sensitivity_analysis.py``, showing how time parameter in MDTs affects clustering performance, both in AMI and ARI. Additional measures of time-wise correlation between CH and AMI are also provided.

### 🧮 Lazy MDT operators

``random_mdt_operator`` (``mdt/random_mdt.py``) returns by default a lazy ``MDTProduct`` instead of the dense (N x N) matrix W = S_{t-1} ... S_0. The step operators are kept (sparse when the views are) and only applied to thin matrices, which is all that ``get_embedding(W, k, "svd")`` needs. Building the dense matrix costs t dense matrix products and memory for t matrices of size N x N, whereas the lazy operator costs t sparse products. The result is the same up to rounding errors. Pass ``lazy=False`` (or call ``W.toarray()``) to get the dense matrix, for methods that read its entries such as GCCA or MVSC (which compute a full SVD or kNN distances between the rows of W). It is then built from the same sparse products, which is about 3 times faster than the dense chain on K-MvMNIST (N = 6000). ``mdt_operator(trajectory, X, lazy=True)`` does the same for any trajectory, and ``mdt_operator(trajectory, X)`` keeps the dense computation. ``experiments/runtimes_mdt_N.py`` times both for the runtime figure.

### 🔊 Noise level and the singular-entropy elbow

Does the noise factor ``s`` of the MvMNIST datasets change the diffusion time ``t`` selected at the elbow of the singular entropy (SE) curve, and does the elbow remain a good choice at high noise? Both scripts are run from the repository root.

```bash
python experiments/noise_elbow.py             # AMI of random MDTs as a function of t, for each noise factor s
python experiments/noise_elbow_analysis.py    # AMI at the SE elbow vs at the best t
```

- ``tables/noise_elbow/`` contains the raw AMI of each repeat (same layout as ``sensitivity_analysis/``) and ``summary.csv``, the output of the analysis (SE elbow, best ``t``, regret).
- Figures are written to ``figures/noise_elbow/``.

### ⚡ Cheaper singular-entropy computation

The SE curve requires one full SVD of the expected operator for each ``t``. ``utilities/entropy_approx.py`` computes the curve on a random subsample of the points instead (kernels, mean operator and powers are rebuilt on the subsample), with the singular values obtained from the eigenvalues of the Gram matrix. ``experiments/singular_entropy_approx.py`` compares the resulting elbow with the exact one on K/L-MvMNIST (all noise factors) and deformed_plane.

```bash
python experiments/singular_entropy_approx.py sweep       # elbow on 3 random subsamples of 1000 points
python experiments/singular_entropy_approx.py summarize   # accuracy of the elbow and AMI cost
python experiments/singular_entropy_approx.py sizes       # same for subsamples of 500, 1000, 2000 and 4000 points
python experiments/singular_entropy_approx.py cost        # time of the curve on n = 500, ..., 6000 points (run alone)
python experiments/singular_entropy_approx.py plot        # figures: exact vs subsampled curve and elbows, cost
```

Results are in ``tables/singular_entropy_approx/`` and the figure is written to ``figures/singular_entropy_approx/``.

### 📈 Larger datasets

``experiments/scaling_N.py`` runs random MDTs (lazy operator, singular entropy on a subsample of 1000 points), Alternating Diffusion, Integrated Diffusion (ID), Multi-view Diffusion Maps (MVD) and the single-view Diffusion Maps on K-MvMNIST and L-MvMNIST generated with the first N images of MNIST, for N from 1000 to 70000 (the ``num_samples`` argument of ``mnist_kuchroo`` and ``mnist_lindenbaum``). The kernels are sparse K-NN matrices (``benchmarks.utilities.get_sparse_kernel_matrix``, same kernel as ``get_kernel_matrix`` without the dense matrix of pairwise distances). ID and MVD are run with their lazy implementations (``integrated_diffusion(X, lazy=True)`` and ``multiview_diffusion(X, lazy=True)``), which never form an N x N operator (or the 2N x 2N operator of MVD) and give the same operators as the dense ones up to rounding errors. The diffusion time of each view in ID needs the full spectrum of the view operator (cubic in N), so it is selected on a random subsample of 2000 points (``utilities.entropy_approx.subsample_spectral_entropy_times``, or pass ``times=`` to ``integrated_diffusion``). The dense implementations are also run as references (rows ``(dense)``), up to N = 6000 for ID and N = 10000 for MVD. Run it alone on the machine if the times are to be used, it resumes where it stopped.

```bash
python experiments/scaling_N.py run        # both datasets, N = 1000, ..., 70000, 10 runs
python experiments/scaling_N.py summarize  # mean and std of the AMI and of the total time
python experiments/scaling_N.py plot       # figures/scaling_N/scaling_N.{pdf,png}
python experiments/scaling_N.py table      # tables/scaling_N/scaling_N.tex
```

Results are in ``tables/scaling_N/`` (one row per N, method and run).

### Credit

This project was developed by Gwendal Debaussart-Joniec, under the supervision of Argyris Kalogeratos at the Centre Borelli, ENS Paris-Saclay.
Datasets used in the experiments partially originate from [this github repository](https://github.com/ChuanbinZhang/Multi-view-datasets/). Synthetic datasets were generated using information from Lindenbaum et al. (2020) and Kuchroo et al. (2022).

### 📄 Citation

Please cite the following paper if you use this code in your research:

```bibtex
@article{debaussart2025multi,
  title={Multi-view diffusion geometry using intertwined diffusion trajectories},
  author={Debaussart-Joniec, Gwendal and Kalogeratos, Argyris},
  journal={arXiv preprint arXiv:2512.01484},
  year={2025}
}
```

You can also find the paper on [arXiv](https://arxiv.org/abs/2512.01484).

## ⚖️ License
This project is licensed under the [GNU General Public License v3.0](LICENSE).