# MBAR for multi-dimensional Umbrella Sampling

English | [日本語](./README_JP.md)

![MBAR workflow](./workflow_en.png)

A Python script for calculating a free-energy surface (potential of mean force, PMF) from multiple umbrella-sampling windows using normal or skewed distribution models. It also provides a mode that uses samples directly and a path-integration mode based on Umbrella Integration.

## Quick start (CPU, normal distributions)

Use the bundled [two-dimensional Wolfe–Quapp test dataset](./test_2DWolfeQuapp/). This CPU example requires **NumPy, SciPy, and NetworkX**, but no CuPy or MPI. It uses two nonperiodic coordinates and the supplied reduced-unit settings `Temp=0.5`, `k_B=N_A=1.0`, so `betainv=0.5`. Do not replace these with the molecular-dynamics unit example elsewhere in this guide.

### 1. Install the required packages

```bash
python3 -m pip install numpy scipy networkx
```

### 2. Prepare the inputs

The inputs are already present in [test_2DWolfeQuapp](./test_2DWolfeQuapp/); no artificial trajectories need to be created. **The first column of every trajectory is always discarded.** The supplied files are used as-is for this execution example; this does not establish that equilibration removal or statistical convergence has been verified.

| File | Contents |
|---|---|
| [trajectory/](./test_2DWolfeQuapp/trajectory/) | 39 windows, `step0.dat`–`step38.dat`; 10,001 rows per window: `time CV1 CV2` |
| [kappa/](./test_2DWolfeQuapp/kappa/) | One 2-by-2 force-constant matrix per window; bias $\frac{1}{2}\boldsymbol{\delta}^{\mathsf T}K\boldsymbol{\delta}$ |
| [meta.dat](./test_2DWolfeQuapp/meta.dat) | 39 trajectory / matrix / restraint-center entries |
| [point.dat](./test_2DWolfeQuapp/point.dat) | 10,000 evaluation points on a 100-by-100 grid over `[-3,3]` in each coordinate |

See [Input files](#4-input-files) for details. Use whitespace-delimited `.dat` files without headers. Put comments on separate lines beginning with `#`.

### 3. Use the supplied configuration

[input.dat](./test_2DWolfeQuapp/input.dat) contains:

```text
dim 2
Temp 0.5
k_B 1.0
N_A 1.0
usecupyQ False
```

The current defaults supply `dist_ApproxQ=False`, `usempi=False`, `chkSkewnessQ=True`, and `SkewNormalDistQ=False`: skewness is checked, but normal models are used. `bootstrapQ=False` and nonperiodic coordinates are also the defaults.

Omit `-x` to use the recommended default MSN+kNN network construction (`makexlistMSNkNNQ=True`), rather than using all evaluation points for optimization. This requires NetworkX. See [the role of the discrete sampling points](#discrete-sampling-points).

### 4. Run the script and inspect the outputs

From the directory containing the script, first make a separate working copy so that the bundled reference outputs remain intact:

```bash
cp -R test_2DWolfeQuapp test_2DWolfeQuapp_run
cd test_2DWolfeQuapp_run
python3 ../MBAR_sND.py \
  -i input.dat -m meta.dat -p point.dat -o FE_mbar_cpu.csv
```

- `FE_mbar_cpu.csv`: 10,000 rows of `CV1, CV2, PMF`, in evaluation-point order. The minimum valid PMF is shifted to zero.
- `MBARweight.csv`: 39 trajectory filenames and internal coefficients in metadata order. This overwrites the copied weight file, not the original.
- With the default `exportSDinfo=True`, statistics CSV files are also written into the copied `trajectory/` directory.
- **Outputs with the same names are overwritten.** Check that the log contains no errors, that the output values are finite, and that window overlap and skewness are reasonable. Creating output files does not by itself establish that the analysis is valid.

For skewed distributions, GPU use, or MPI, see [Modes and parallel execution](#7-modes-and-parallel-execution). Before fitting skewed distributions, read the [auxiliary-output and backup precautions](#91-auxiliary-files-written-during-skewed-distribution-fitting).

See [Section 5](#5-bundled-wolfequapp-test-example) for the supplied result and the alternative configuration. Relative input paths are interpreted against the working directory; do not run from the script directory without first changing into the copied dataset.

## About this program

The full name is **Multistate Bennett Acceptance Ratio calculation for multi-dimensional Umbrella Sampling**. In the script name, `sND` stands for skew-Normal distribution.

This README describes the current implementation of [MBAR_sND.py](./MBAR_sND.py). The method adapts standard MBAR to umbrella sampling through distribution approximations. The skewed model is the **multivariate modified skew-normal distribution** developed by Mondal and colleagues from Azzalini's skew-normal distribution. See [References](#10-tests-reproducibility-and-citation) for the theory.

The program is intended for molecular-dynamics data across different systems, collective variables (CVs), and dimensionalities. Some MD packages may not support matrix-valued bias potentials directly and may require a dedicated patch. Check that the restraint used to generate the data agrees with this script's definition of `K`.

**For production calculations, use `dist_ApproxQ=False`.** Setting `dist_ApproxQ=True` enables an experimental speed optimization. This recommendation does not guarantee validity for every combination of settings.

## Contents

- [Quick start (CPU, normal distributions)](#quick-start-cpu-normal-distributions)
- [About this program](#about-this-program)
- [1. Calculation overview](#1-calculation-overview)
- [2. Requirements](#2-requirements)
- [3. Running the script](#3-running-the-script)
- [4. Input files](#4-input-files)
- [5. Bundled Wolfe–Quapp test example](#5-bundled-wolfequapp-test-example)
- [6. Configuration reference](#6-configuration-reference)
- [7. Modes and parallel execution](#7-modes-and-parallel-execution)
  - [Bootstrap uncertainty estimation](#78-bootstrap-uncertainty-estimation)
- [8. Output files](#8-output-files)
- [9. Precautions and troubleshooting](#9-precautions-and-troubleshooting)
- [10. Reproducibility and citation](#10-reproducibility-and-citation)

## 1. Calculation overview

The standard distribution-model MBAR calculation proceeds approximately as follows:

1. Read the configuration, window metadata, and PMF evaluation points.
2. Calculate the mean and variance or covariance from each window's trajectory.
3. If enabled, evaluate skewness and estimate distribution parameters by EM for windows at or above the threshold.
4. Select `xlist`, the discrete sampling points used for distribution normalization and optimization across windows.
5. Construct the objective from bias Boltzmann factors and the distribution models, then optimize a coefficient for each window using SciPy's L-BFGS-B.
6. Evaluate the PMF at the requested points and output it after shifting the minimum over those points to zero.

The code defines the bias potential for window $i$ as:

$$
\begin{aligned}
U_i(\boldsymbol{s}) &=
\frac{1}{2}(\boldsymbol{s}-\boldsymbol{r}_i)^{\mathsf T}
K_i(\boldsymbol{s}-\boldsymbol{r}_i),\\
\beta &= \frac{1}{T k_{\mathrm B}N_{\mathrm A}}.
\end{aligned}
$$

Here, $\boldsymbol{r}_i$ is the restraint center (`ref`) and $T$ is `Temp`.

For periodic coordinates, coordinates are moved to an image near the reference point before taking differences.

In distribution-model mode, the implemented PMF calculation has the following form:

$$
\begin{aligned}
c_i &= \left(\sum_{\boldsymbol{x}\in\mathcal X}p_i(\boldsymbol{x})\right)^{-1},\\
P_{\mathrm{model}}(\boldsymbol{s}) &= \sum_i p_i(\boldsymbol{s})c_i,\\
D(\boldsymbol{s}) &= \sum_i \exp\!\left(f_i-\beta U_i(\boldsymbol{s})\right),\\
F(\boldsymbol{s}) &= -\beta^{-1}\log\frac{P_{\mathrm{model}}(\boldsymbol{s})}{D(\boldsymbol{s})}.
\end{aligned}
$$

Here, $\mathcal X$ is `xlist`, $p_i$ is a window's distribution, and $f_i$ is its internal dimensionless optimization coefficient. Normalization over `xlist` uses a simple sum of densities; there is no input mechanism for general quadrature weights or grid-cell volumes.

This normalization is intended to compensate for offsets that depend on the number of points. The theoretical details, including assumptions about sample counts, correlations, and point placement, are described in the cited manuscript, which is currently submitted.

`normalMBARQ=True` and `calcUmbrellaIntegration=True` select separate calculation paths. See [Modes and parallel execution](#7-modes-and-parallel-execution).

## 2. Requirements

### Required packages

- Python 3. The reported test environment uses Python 3.11.7. The use of f-strings requires at least Python 3.6 syntactically, but this does not establish a minimum supported version including dependencies.
- NumPy
- SciPy

For a CPU installation:

```bash
python3 -m pip install numpy scipy
```

### Additional dependencies by feature

| Feature | Additional requirements |
|---|---|
| GPU execution, `usecupyQ=True` | CuPy and an environment providing `cupyx.scipy.special.ndtr`, along with a compatible GPU, driver, and runtime |
| MPI execution, `usempi=True` | mpi4py, an MPI runtime, and an MPI launcher |
| MST / MST+kNN generation of the discrete sampling points | NetworkX |

```bash
python3 -m pip install networkx
python3 -m pip install mpi4py
```

CuPy installation depends on the GPU, CUDA, and other runtime details. Choose the appropriate distribution. You can use any suitable environment manager, such as Anaconda. This directory does not include a dependency manifest that pins package versions.

### Reported test environment

| Component | Reported environment |
|---|---|
| OS | macOS / Ubuntu |
| Python | 3.11.7 |
| NumPy | 1.26.4 |
| SciPy | 1.13.1 |
| NetworkX | 3.2.1 |
| CuPy | 13.6.0 |
| mpi4py | 4.0.3 |

These versions describe a reported test environment; they do not mean that every environment and feature combination has been tested. GPU, driver, CUDA, and MPI runtime details, as well as recommended memory sizes, are not specified.

**The defaults require CuPy and NetworkX.** To run without CuPy, use `usecupyQ=False` and `dist_ApproxQ=False`. The [bundled CPU example](#5-bundled-wolfequapp-test-example) disables CuPy but retains NetworkX for the recommended network construction.

NumPy and SciPy are required even when using a GPU. The entire calculation is not moved to the GPU.

For environments such as CuPy 8.3.0, GPU `log_ndtr` is optional: the script detects the function rather than requiring a specific version. When unavailable, exact EM log-CDF evaluation transfers the arguments to the CPU and uses SciPy's `log_ndtr`, with one warning per process. Other GPU operations remain on the GPU; transfers may add overhead. This compatibility path is tested with a simulated older CuPy API, not an actual CuPy 8.3.0 GPU installation. A compatible CUDA/driver installation and the required `ndtr` remain necessary.

## 3. Running the script

```bash
python3 MBAR_sND.py \
  -i input.dat \
  -m meta.dat \
  -p point.dat \
  -o MBAR_PMF.csv
```

| Option | Default | Description |
|---|---|---|
| `-h`, `--help` | Not applicable | Show help and exit |
| `-i`, `--input` | `./input.dat` | Configuration file |
| `-m`, `--meta` | `./meta.dat` | Window list, force-constant files, and restraint centers |
| `-p`, `--points` | `./point.dat` | Coordinates at which to evaluate the PMF |
| `-x`, `--xlist` | Unspecified; internally `False` | Input file containing the discrete sampling points for optimization |
| `-o`, `--output` | `./MBAR_PMF.csv` | PMF output file |
| `-ox`, `--outputxlist` | `./xlist.csv` | Output file for the discrete sampling points; writing requires `exportxlist=True` |

`-x` and `-p` serve different purposes: `-x` supplies the discrete sampling points for optimization and normalization, whereas `-p` supplies the evaluation points for the final PMF.

Relative paths are generally interpreted against **the working directory at execution time**. Paths inside the metadata are not automatically resolved relative to the metadata file's directory.

Output directories are not created automatically. Review the [precautions](#9-precautions-and-troubleshooting), including cases in which existing files or input files may be replaced.

## 4. Input files

### 4.1 Common parsing rules

The shared `readfile` function handles general input for configuration, metadata, trajectories, force constants, and the discrete sampling points.

- `.dat`: whitespace-delimited; consecutive spaces and tabs are treated as separators.
- `.csv`: comma-delimited using simple string splitting, not a full CSV parser with quoting and escaping.
- **Any line containing `#` anywhere is ignored in its entirety.** An inline comment also removes the configuration or data preceding it on that line.
- Blank lines in `.dat` files are skipped. Blank lines in `.csv` files are not properly filtered, so do not include them.
- Headers are not detected automatically. Put descriptions on separate lines beginning with `#`.
- Extension checks are case-sensitive. Use lowercase `.dat` or `.csv`.
- There is no exhaustive validation for empty inputs, nonnumeric data, or inconsistent column counts.

Statistics CSV files use a separate reading path. Do not add comments or headers to them.

### 4.2 Configuration: `input.dat`

Specify exactly two items per line: `setting_name value`. Do not include an equals sign.

```text
dim 2
Temp 300.0
usecupyQ False
dist_ApproxQ False
```

Values are executed as Python expressions using `exec`.

- Write booleans as `True` or `False`.
- Do not put whitespace inside expressions in `.dat` files.
- For example, `periodicmin np.array([-np.pi,-np.pi])` is valid.
- Use `.dat` for settings containing arrays to avoid conflicts with comma splitting.
- Unknown setting names are not automatically rejected; check spelling carefully.
- **This format can execute arbitrary Python code. Use only trusted configuration files.**

The following settings must be supplied for a valid calculation:

| Setting | Description |
|---|---|
| `dim` | Number of coordinates; the default `0` cannot be used for calculation |
| `Temp` | Temperature; no class default |
| `k_B` | Boltzmann constant consistent with the energy unit; no class default |
| `N_A` | Avogadro constant or another conversion factor making `Temp*k_B*N_A` the intended thermal energy; no class default |

Units are not converted automatically. Keep the energy units of $T k_{\mathrm B}N_{\mathrm A}$ (`Temp*k_B*N_A`), $U_i$, and the output PMF consistent. Each element of `K` has units of energy divided by the units of the two corresponding coordinates.

The following is an example of units for use with PLUMED. Temperature and energy units depend on the simulation; do not assume these units apply universally.

| Quantity | Example |
|---|---|
| `Temp` | The desired temperature in K |
| Energy / PMF | kJ/mol |
| `k_B` | `1.38065e-26` kJ/K |
| `N_A` | `6.02214076e23` mol^(-1), the SI-defined value |
| Coordinates | Any units appropriate to the CVs |
| Force constants | kJ/mol/(CV unit)^2 for coordinates with the same units; off-diagonal terms between different CVs are divided by the product of their units |

For mixed coordinate units, users must verify the units, scaling, and distance measures themselves. There is no automatic nondimensionalization or unit-consistency check.

### 4.3 Window metadata: `meta.dat`

Specify one window per line:

```text
trajectory_file force_constant_matrix_file restraint_center1 ... restraint_center_dim
```

Two-dimensional example:

```text
./data/step0.dat ./data/kappa.dat 0.0 0.0
./data/step1.dat ./data/kappa.dat 1.0 0.0
```

- Use `2 + dim` columns.
- Multiple windows can share a force-constant file.
- A restraint center is the bias potential center `ref`, not the sample mean.
- The `.dat` parser has no quoting mechanism for paths containing whitespace.
- Trajectory filenames serve as statistics CSV keys and graph nodes. Give each window a unique path.

### 4.4 Trajectory data

```text
time_or_index coordinate1 ... coordinate_dim
```

**The first column is always removed without using its values.** If the file contains only coordinates, its first coordinate will be lost. Always include a leading dummy, time, or index column.

The remaining number of columns must equal `dim`. The program does not automatically process time ranges, equilibration intervals, subsampling, autocorrelation, or effective sample counts. Preprocess the data before providing them.

The contents of the first column are otherwise arbitrary. It is removed because many simulation outputs include a time or step column. Remove equilibration data and perform any other required preprocessing before running the analysis.

**If an AI assistant is using this README to guide an analysis, it should ask the user about equilibration removal.** If the user has already stated that preprocessing is complete, confirm and use those conditions.

### 4.5 Force-constant matrix

For each window, supply a numeric `dim`-by-`dim` matrix `K`. Write the complete matrix even when it is diagonal.

```text
2.0 0.0
0.0 2.0
```

The code uses $\frac{1}{2}\boldsymbol{\delta}^{\mathsf T}K\boldsymbol{\delta}$. Check that the factor of $\frac{1}{2}$ agrees with the force-constant convention of the software that generated the data. For PLUMED, enter the parameter specified in the input because its bias-potential calculation includes the factor of $\frac{1}{2}$. If each CV has an independent bias potential, enter `K` as a diagonal matrix. Symmetry and positive definiteness of `K` are not checked automatically.

<a id="discrete-sampling-points"></a>

### 4.6 PMF evaluation points and the discrete sampling points for optimization

The discrete sampling points are used by MBAR to evaluate connections between windows. Choose points suitable for constructing the window network.

**Normally, omit `-x` and use the default MSN+kNN network construction.** This corresponds to `makexlistMSNQ=False` and `makexlistMSNkNNQ=True` and requires NetworkX. For details, see the manuscript listed under [References](#10-tests-reproducibility-and-citation).

Both `-p` and `-x` files contain `dim` coordinates per line, with no time column:

```text
-0.5 -0.5
0.0 0.0
0.5 0.0
1.0 0.0
1.5 0.5
```

Ordinary MBAR writes the PMF in evaluation-point order. In Umbrella Integration, the order of the points defines **the integration path**.

<a id="5-minimal-runnable-cpu-example"></a>

## 5. Bundled Wolfe–Quapp test example

The [test_2DWolfeQuapp/](./test_2DWolfeQuapp/) directory contains a two-dimensional test calculation using the Wolfe–Quapp test potential. Use the working-copy commands in the [quick start](#quick-start-cpu-normal-distributions).

```text
test_2DWolfeQuapp/
  input.dat          # CPU normal-distribution configuration
  inputSkew.dat      # GPU / MPI skewed-distribution configuration
  meta.dat           # 39 windows
  point.dat          # 100 x 100 PMF evaluation grid
  callmbar.sh        # launch from inside this directory
  trajectory/        # step0.dat ... step38.dat
  kappa/             # kappa0.dat ... kappa38.dat
  FE_mbar.csv        # supplied PMF result
  MBARweight.csv     # supplied window coefficients
```

### 5.1 Data and settings

- Each trajectory contains 10,001 samples with time spanning `0` to `500`. The first column is discarded; the remaining two columns are the CVs. The physical time unit and equilibration protocol are not specified by these files.
- The [metadata](./test_2DWolfeQuapp/meta.dat) supplies each window's own force-constant file and restraint center. Retain all entries and the full matrices, including off-diagonal elements.
- The [CPU configuration](./test_2DWolfeQuapp/input.dat) sets `Temp=0.5`, `k_B=1.0`, `N_A=1.0`, and `usecupyQ=False`. The resulting thermal energy is `0.5` in the input energy units; do not interpret this as the previous 300 K / kJ/mol example.
- The default network construction selects the discrete sampling points separately from the 10,000 evaluation points. Both coordinates are nonperiodic.
- Evaluation-point order is x-major: y varies fastest. The PMF output retains this order.

### 5.2 Supplied result and comparison

The supplied [FE_mbar.csv](./test_2DWolfeQuapp/FE_mbar.csv) has **10,000 rows and three numeric columns**, without a header. Its first two columns match the evaluation grid. The supplied [MBARweight.csv](./test_2DWolfeQuapp/MBARweight.csv) has **39 rows**, each containing a trajectory filename and an internal coefficient.

For orientation, the supplied PMF is finite at all 10,000 points, spans approximately `0` to `195.61908424`, and has its grid minimum at `(0.27272727, 1.78787879)`. These describe the file included with the dataset, not an analytical solution or a guaranteed tolerance for a new run. Its exact generation environment and numerical acceptance tolerance have not been supplied.

Compare a new `FE_mbar_cpu.csv` with the supplied result after checking coordinate order, valid-point masks, and the same zero reference. Record the Python / NumPy / SciPy / NetworkX versions and settings. Numerical agreement alone does not demonstrate sampling convergence.

### 5.3 Launch script and skewed-distribution variant

[callmbar.sh](./test_2DWolfeQuapp/callmbar.sh) runs `python ../MBAR_sND.py` with the CPU configuration and writes `FE_mbar.csv`. **It overwrites the PMF and weight files in the working directory**, so use it only in a separate copy. The quick start uses `python3` explicitly and a different PMF filename.

[inputSkew.dat](./test_2DWolfeQuapp/inputSkew.dat) instead enables `usempi=True`, `usecupyQ=True`, `chkSkewnessQ=True`, `skewnessTH=0.0`, and `SkewNormalDistQ=True`. It is not the CPU quick start. It requires a working CuPy / CUDA environment and mpi4py; `dist_ApproxQ` remains `False` by default. From a separate copied dataset, a two-rank example is:

```bash
mpiexec -n 2 python3 ../MBAR_sND.py \
  -i inputSkew.dat -m meta.dat -p point.dat -o FE_mbar_skew.csv
```

Choose the MPI process count and GPU allocation for your machine. Skew fitting writes auxiliary trajectory files and statistics; read the [backup precautions](#91-auxiliary-files-written-during-skewed-distribution-fitting) first. Normal and skewed models need not give identical PMFs. Neither supplied configuration enables bootstrap uncertainty estimation; see [Section 7.8](#78-bootstrap-uncertainty-estimation) to configure it separately, including an explicit block length.

## 6. Configuration reference

The tables below describe the defaults in `constClass` and how the settings are used. As noted above, `Temp`, `k_B`, and `N_A` are additional required settings with no defaults.

### Basic settings and calculation backends

| Setting | Default | Description |
|---|---|---|
| `dim` | `0` | Number of coordinates |
| `usecupyQ` | `True` | Import CuPy and use the GPU path, mainly for skewed-distribution EM calculations |
| `dist_ApproxQ` | `False` | If `True`, approximate the normal CDF in distribution evaluation and related calculations; requires GPU mode |
| `usempi` | `False` | Enable MPI parallel execution |
| `Ngpus` | `1` | GPU assignment cycle under MPI; when not `1`, the device number is `rank % Ngpus`. Use a positive integer |
| `parallelPy` | `2` | Number of processes for CPU EM evaluation; `1` runs serially. Use a positive integer |
| `allperiodicQ` | `False` | Periodicity flag applied to every dimension when `periodicQlist` is unspecified; updated to `any(periodicQlist)` after reading settings |
| `periodicQlist` | `None` | Per-dimension periodicity flags in the original CV coordinates; overrides `allperiodicQ` when supplied. Exactly `dim` entries, each `True` or `False` |
| `periodicmin` | NumPy array of length 50, all entries `-1.0e30` | Lower bounds for periodic coordinates; nonperiodic entries are not used for correction |
| `periodicmax` | NumPy array of length 50, all entries `1.0e30` | Upper bounds for periodic coordinates; nonperiodic entries are not used for correction |

### Distributions and estimation

| Setting | Default | Description |
|---|---|---|
| `chkSkewnessQ` | `True` | Calculate skewness and kurtosis and check whether to switch to a skewed distribution |
| `SkewNormalDistQ` | `False` | Estimate and use a skewed distribution when the skewness criterion reaches the threshold |
| `skewnessTH` | `0.5` | A window is eligible for switching when `abs(skewness) >= skewnessTH` |
| `sND_llhTh` | `1.0e-7` | EM convergence criterion: $\lvert\ell_{\mathrm{fin}}-\ell_{\mathrm{ini}}\rvert \le \epsilon_{\mathrm{EM}}\lvert\ell_{\mathrm{ini}}\rvert$, where $\epsilon_{\mathrm{EM}}$ is `sND_llhTh`; equivalent to the previous relative-change criterion when the initial likelihood is nonzero |
| `NiterSkew` | `10` | Number of additional initial-value trials after the first fit; use a positive integer |
| `normalMBARQ` | `False` | Use all samples instead of the discrete sampling points for distribution-model optimization |
| `indicatorRange` | `0.1` | Distance radius for counting samples during PMF evaluation with `normalMBARQ=True` |
| `distmin` | `0.002` | Distribution-density cutoff for excluding windows when `normalMBARQ=True` |
| `pmfDensityMin` | `0.0` | Nonnegative finite lower bound on the PMF target density. Points with density at or below this value are invalid and output as NaN; see Section 7.8 |
| `calcUmbrellaIntegration` | `False` | Perform path integration between evaluation points instead of MBAR |

`NiterSkew` is not the EM iteration limit. For skewness evaluation, trajectories with more than 50,000 samples are randomly subsampled to 50,000. Each additional `ini_xi` is the mean of approximately one tenth of the full sample set (at least one sample). Initial covariance and skewness use the full sample set. Small datasets can still lead to singular matrices.

### Discrete sampling points for optimization and output

| Setting | Default | Description |
|---|---|---|
| `makexlistMSNQ` | `False` | Generate points along edges of a minimum spanning tree (MST) based on distribution overlap |
| `makexlistMSNkNNQ` | `True` | Generate points along the union of MST and k-nearest-neighbor graph edges |
| `makexlistQ` | `False` | Use means and inter-window midpoints that satisfy distance conditions |
| `MBAR_Ninternal` | `2` | Number of interior points per edge for MST / MST+kNN |
| `kNN_number` | `3` | Number of neighbors selected per node; final degrees can exceed this number because the graph is undirected |
| `tol` | `False` | Tolerance passed to `scipy.optimize.minimize` for MBAR; `False` uses SciPy's default |
| `chkMBARconvQ` | `True` | Reject an unsuccessful MBAR optimization. `False` warns and continues with a finite, valid returned solution; EM optimization is unaffected |
| `reuseMBARgraphQ` | `False` | Reuse `MBARgraph.json`, or create it if absent, for MST/MST+kNN point generation |
| `reuseMBARweightQ` | `False` | Read `MBARweight.csv` as the initial MBAR coefficients |
| `exportxlist` | `False` | Write the discrete sampling points actually used for optimization to the `-ox` destination |
| `exportSDinfo` | `True` | Export window statistics and distribution parameters to CSV |
| `importSDinfo` | `False` | Read statistics CSV files for ordinary MBAR with at least two dimensions; ignored with a warning in one dimension or UI, which instead reads trajectories |
| `exportLikelihoodQ` | `False` | Compare per-window normal and modified skew-normal model log-likelihoods |
| `whileNmax` | `1000000` | EM loop iteration limit for each trial; a positive integer. The initial update is separate, followed by at most this many loop updates. A nonconvergent trial is skipped with a warning |

The unused `fthreshold` setting has been removed. Delete it from older configuration files; specifying it now terminates with an explanatory error. It is not a replacement for `sND_llhTh` or MBAR's `tol`.

When graph reuse is enabled, the existing graph is used without checking that its weights or calculation settings match the current run. Its weights can therefore change the result; remove the file to rebuild it. The JSON file is not the SHS4py pickle graph format. Graph reuse requires MST or MST+kNN generation and cannot be combined with `-x`, direct-sample MBAR, or umbrella integration. Coefficient reuse reads the existing CSV before optimization and still performs optimization; the file must contain finite values for all current windows. Malformed files and incompatible dimensions are errors.

### Bootstrap uncertainty settings

| Setting | Default | Description |
|---|---|---|
| `bootstrapQ` | `False` | Enable nonparametric moving-block bootstrap for distribution-model MBAR |
| `bootstrapN` | `1000` | Number of bootstrap replicates, excluding the original calculation; integer >= 2 |
| `bootstrapBlockLength` | `None` | Required when enabled: positive integer block length in frames, no greater than the sample count in any window |
| `bootstrapSeed` | `0` | Nonnegative integer seed; independent streams by replicate, metadata window index, and sampling/fitting purpose |
| `bootstrapReference` | `"minimum"` | `"minimum"`, `"mean"`, or `"point"`; see Section 7.8 |
| `bootstrapReferenceIndex` | `None` | Required for `"point"`: zero-based row index in the `-p` evaluation file |
| `bootstrapOutput` | `"./MBAR_bootstrap"` | New results directory; its parent must exist and the directory itself must not already exist |
| `bootstrapSaveReplicates` | `False` | Save raw and aligned PMFs for the original calculation and all replicates in `replicates.npz` |

Bootstrap requires original trajectories, distribution-model MBAR, and NumPy >= 1.17 for the random-stream API. Combining it with `importSDinfo=True`, `normalMBARQ=True`, or Umbrella Integration is rejected, including in one dimension. There are no new package dependencies.

### Recommended settings and defaults

- Recommended defaults are `dist_ApproxQ=False`, `chkSkewnessQ=True`, and `NiterSkew=10`. Explicit configuration values still override them.
- For production, use `dist_ApproxQ=False`. `True` is an experimental speed optimization.
- Normally use `chkSkewnessQ=True` to inspect skewness. Use normal distributions (`SkewNormalDistQ=False`) when prioritizing speed; consider skewed distributions (`SkewNormalDistQ=True`) when prioritizing accuracy. The latter is not a guarantee of greater accuracy. The default for `SkewNormalDistQ` remains `False`, so skewed-distribution EM fitting is not enabled automatically.
- Choose `skewnessTH` for your system. A skewness value above 1.0 may indicate that the distribution is too skewed for an adequate fit with the skewed model. This is separate from the code's switching threshold of `0.5` and does not cause an automatic stop.
- The recommended and default `NiterSkew` is **10**. Consider **1** if computation time is an issue.
- Start with the defaults for `sND_llhTh`, `tol`, discrete-sampling-point generation, `MBAR_Ninternal`, `kNN_number`, `distmin`, and `indicatorRange`, then validate them for your system.
- Validate the distribution parameters, discrete sampling points, and optimization for your system and available data.

When migrating from older settings, note that skewness and kurtosis calculation and their statistics CSV output are now enabled by default. To reload an older cache containing only `ave.csv` and `cov.csv`, explicitly set `chkSkewnessQ=False`, or use `importSDinfo=False` to recompute statistics including skewness and kurtosis. Missing required CSV files still cause an error. The defaults `usecupyQ=True` and `usempi=False` have not changed.

## 7. Modes and parallel execution

### 7.1 CuPy and CDF approximation

EM now sums **logarithms of CDF values**, not CDF values, for its log-likelihood. Exact CPU evaluation uses SciPy `log_ndtr`; exact GPU evaluation uses CuPy `log_ndtr` when present, otherwise the explicit CPU compatibility path described above. This corrects the likelihood used for convergence and selection among initial-value trials, so fits and bootstrap results can differ from older runs; recompute cached models rather than mixing results. For `dist_ApproxQ=True`, evaluation retains the approximate CDF and sums its logarithm. Zero, nonfinite, or out-of-range approximate probabilities cause an explanatory error recommending `dist_ApproxQ=False`; no probability floor or silent substitution of the exact CDF is used. EM trial acceptance still requires optimizer success; generalized-EM acceptance of unsuccessful optimizer results has not been introduced.

| `usecupyQ` | `dist_ApproxQ` | Behavior |
|---|---|---|
| `False` | `False` | CPU execution; do not import CuPy / cupyx |
| `False` | `True` | Terminate with an error explaining that approximation requires CuPy and GPU mode |
| `True` | `False` | Import CuPy; use SciPy / cupyx CDF functions |
| `True` | `True` | Import CuPy; use the Bhaduri-Jennings CDF approximation |

If CuPy or the required cupyx function cannot be imported in GPU mode, the script terminates with an explanatory `SystemExit`. It does not automatically fall back to the CPU. This initial check verifies importability, not GPU availability, memory capacity, or successful execution of GPU calculations.

The check occurs before selecting the main calculation mode. Even normal-only calculations and Umbrella Integration require both flags to be `False` when CuPy is unavailable.

### 7.2 Normal and skewed distributions

To use normal distributions while checking skewness as recommended:

```text
chkSkewnessQ True
SkewNormalDistQ False
dist_ApproxQ False
```

To skip skewness evaluation as well, set `chkSkewnessQ=False`. For CPU execution, also set `usecupyQ=False`.

To evaluate skewness and fit skewed distributions where needed:

```text
chkSkewnessQ True
SkewNormalDistQ True
skewnessTH 0.5
NiterSkew 10
dist_ApproxQ False
```

Even with both distribution flags enabled, windows below the threshold retain normal models. For CPU fitting, also use `usecupyQ=False` and `dist_ApproxQ=False`.

Skewed-distribution fitting uses mean-centered coordinates transformed by `SQ`. In one dimension, the implementation uses:

$$
\mathrm{SQ}=\begin{bmatrix}\sigma^{-2}\end{bmatrix},
\qquad q=\frac{x-\bar{x}}{\sigma^2}.
$$

Here $\sigma^2$ is the population variance from the existing `np.std` convention (`ddof=0`). This is not scaling by the inverse standard deviation $1/\sigma$. In two or more dimensions, the existing covariance-eigenvector transformation with $1/\sqrt{\lambda_k}$, where $\lambda_k$ is a covariance eigenvalue, is retained. Do not interpret stored parameters such as `xi` as values in the original coordinate system.

If a trajectory has zero one-dimensional variance or any zero multidimensional covariance eigenvalue, the script treats this as an analysis or data-processing problem and **terminates with an explanatory error**. Negative values, NaN, and Inf are also rejected before reciprocals or inverses are calculated. Invalid windows are not silently dropped, nor are variances replaced with small constants. Zero is checked without an approximate tolerance; arbitrarily small positive variances and eigenvalues are accepted.

**Skewed-distribution fitting writes auxiliary files. Existing files are renamed to numbered backups, but the contents at an input path can still change. Read the [backup precautions](#91-auxiliary-files-written-during-skewed-distribution-fitting) before running.** The uninitialized one-dimensional `SQ` issue B03 and one-dimensional UI-gradient issue B04 have been fixed. Other limitations, including statistics reload restrictions, still apply.

### 7.3 Priority of the discrete sampling points for optimization

The first applicable path in this list is used:

1. `normalMBARQ=True`: use samples from all windows.
2. `-x` specified: use the supplied discrete sampling points.
3. `makexlistMSNQ=True`: generate MST sampling points.
4. `makexlistMSNkNNQ=True`: generate MST+kNN sampling points.
5. `makexlistQ=True`: generate sampling points using means and midpoints.
6. Otherwise: use the PMF evaluation points supplied with `-p`.

Thus, `normalMBARQ` takes precedence over `-x`. To use `makexlistQ=True`, set the two higher-priority generation flags to `False`.

MST / MST+kNN edge weights are $w_{ij}=\min\!\left(-p_i(\bar{\boldsymbol{s}}_j),-p_j(\bar{\boldsymbol{s}}_i)\right)$, obtained by evaluating each window's density at the other window's mean $\bar{\boldsymbol{s}}_i$ (`ave`). This is not ordinary kNN based on Euclidean coordinate distances. Function and configuration names use `MSN`, but the operation is a minimum spanning tree.

The current MST-based generators start with the first window's mean and then add interior points along selected edges. They do not necessarily include every window's mean.

### 7.4 Direct-sample mode

```text
normalMBARQ True
importSDinfo False
```

This mode retains all window trajectories in memory and uses their samples for optimization. During PMF evaluation, it counts samples within a distance strictly less than `indicatorRange` from each evaluation point and excludes windows with distribution density below `distmin`.

This mode uses all trajectory samples in the optimization. Its PMF evaluation differs from distribution-model mode: it excludes windows based on density and counts samples within a finite radius. Do not assume numerical agreement with other libraries unless you match their evaluation methods and conditions.

### 7.5 Periodic coordinates

Example for two angular coordinates with bounds `[-pi, pi]`:

```text
allperiodicQ True
periodicmin np.array([-np.pi,-np.pi])
periodicmax np.array([np.pi,np.pi])
```

If `periodicQlist` is unspecified, `allperiodicQ` is applied to every dimension as before. `True` produces an all-`True` list and `False` an all-`False` list.

Example with an angle in the first dimension and a nonperiodic distance in the second:

```text
periodicQlist [True,False]
periodicmin np.array([-np.pi,0.0])
periodicmax np.array([np.pi,0.0])
```

- An explicit `periodicQlist` overrides `allperiodicQ`. Periodic dimensions in a mixed list remain enabled even if the input also says `allperiodicQ=False`.
- After reading settings, `allperiodicQ` is set to `any(periodicQlist)`: it is `False` only when every entry is `False`.
- Supply exactly `dim` booleans. Tuples and one-dimensional NumPy arrays are accepted, but `1`, `0`, and strings are not substitutes for booleans. `dim` must be a positive integer.
- If any dimension is periodic, bounds must be one-dimensional numeric arrays containing at least `dim` entries. In periodic dimensions, both bounds and the width must be finite, and `periodicmax > periodicmin` is required. Invalid configurations terminate during input setup.
- Nonperiodic coordinates are left unchanged; no artificial period is inferred. The second-dimension `0.0` entries above are unused placeholders and may be equal.
- These flags refer to the original CVs. The same mask is used for periodic corrections of trajectories, means, distribution evaluations, restraint energies, generated points, and UI gradients. Every MPI rank normalizes the same settings before calculation.

For EM, trajectories in the original CVs are first unwrapped around the restraint center and then transformed by `SQ`. Both CPU and CuPy subsequently use the plain difference `X - xi`. Since `SQ` can mix dimensions, original periods and masks are not reapplied after transformation. **The former extra correction of transformed coordinates in CPU EM has been removed, so periodic CPU skewed-distribution fits may differ from older results.** Nonperiodic EM and the existing CuPy coordinate-difference calculation are unchanged.

Periodicity settings are not stored in statistics CSV files. Reload using the same flags and bounds as when the files were created. If you change the settings or have skewed models fitted with the old extra CPU correction, use `importSDinfo=False` to recompute from trajectories.

Regression tests compare mixed-periodicity PMFs with manually unwrapped nonperiodic data, statistics reloads, real MPI execution, and CPU versus NumPy-mocked CuPy EM differences, expectations, and likelihoods. **Accuracy and compatibility on actual GPU hardware still require separate validation.**

### 7.6 MPI and CPU process parallelism

Example configuration:

```text
usempi True
usecupyQ False
dist_ApproxQ False
parallelPy 1
```

Launch with:

```bash
mpiexec -n 4 python3 MBAR_sND.py -i input.dat -m meta.dat -p point.dat
```

- Window analysis, bias and distribution matrix construction, and PMF evaluation are distributed.
- MBAR's L-BFGS-B optimization itself runs on rank 0.
- CPU `parallelPy` controls EM evaluation processes, not MPI process counts or BLAS threads.
- Combining MPI and CPU process parallelism increases the total number of processes. Start with `parallelPy=1`.
- With GPU execution and `Ngpus != 1`, each rank selects device `rank % Ngpus`.
- With `Ngpus=1`, no explicit device selection occurs; CuPy's current device is used.
- Default graph generation requires NetworkX.
- Recommended configurations for MPI comparisons, GPU assignment, and performance have not been finalized.

### 7.7 Umbrella Integration

**Umbrella Integration is a serial test-calculation mode. Normally run it with `usempi=False`.** Integration and gradient evaluation inside `calcUmbInt` use no MPI communication or process parallelism. The uninitialized `comm` issue B02 has also been fixed.

```text
calcUmbrellaIntegration True
usempi False
usecupyQ False
dist_ApproxQ False
importSDinfo False
exportSDinfo False
```

After the ordinary window-analysis stage, adjacent points in `point.dat` are joined by straight segments. The dot product with the gradient is integrated using SciPy's `quad`.

- Even when launched with `usempi=True`, only the root process integrates using all windows. Other ranks neither integrate nor write the output.
- MPI work before integration, such as window analysis, and ordinary MBAR parallelism are unchanged. EM evaluation controlled by `parallelPy` is separate from integration.
- Serial integration disables MPI and process parallelism for that stage. It does not configure NumPy / BLAS thread counts or CPU affinity.
- The first evaluation point has PMF zero.
- Unlike MBAR, this mode does not shift the minimum PMF to zero afterward.
- Do not place identical points consecutively: constructing the direction vector would divide by zero.
- This is path integration, not a mode for passing an arbitrarily ordered multidimensional grid.
- This branch does not call the output paths for MBAR weights, discrete sampling points, or statistics CSV files.
- The one-dimensional gradient is $g(x)=\beta^{-1}\sigma^{-2}(x-\bar{x})-K_{00}(x-r)$, where $\bar{x}$ is `ave` and $r$ is `ref`. Since `sigmainv` is $1/\sigma$, squaring it gives the inverse variance. The one-dimensional path does not reference `covinv`. Multidimensional calculations retain the inverse-covariance expression.
- For periodic coordinates, differences from the mean and from the restraint center are corrected separately before evaluating the gradient.

### 7.8 Bootstrap uncertainty estimation

Enable bootstrap with an explicit block length:

```text
bootstrapQ True
bootstrapN 1000
bootstrapBlockLength 100
bootstrapSeed 12345
bootstrapReference 'mean'
pmfDensityMin 0.0
bootstrapOutput './MBAR_bootstrap'
bootstrapSaveReplicates False
```

Add these lines to an otherwise valid distribution-model MBAR configuration. The block length above is an example, not a recommendation for a particular trajectory. For CPU runs, use `usecupyQ=False` and `dist_ApproxQ=False`. Inspect a smaller trial run, for example 200 replicates, before increasing the count and checking that errors and interval endpoints stabilize. Computational cost grows roughly with the number of replicates; for example, `bootstrapN=1000` can take roughly 1,000 times as much computation. Bootstrap analysis with skew-normal distributions is not recommended.

#### Resampling and refitting

Each window is resampled independently, without resampling the windows themselves. Contiguous blocks are drawn with replacement from all possible starts `0` through `N_i - block_length`, concatenated, and truncated to exactly `N_i` frames. Blocks do not wrap from the end to the beginning of a trajectory. All CVs in a frame are sampled together, preserving their joint structure.

Choose a block length appropriate to the temporal correlations, and inspect sensitivity to that choice. Length 1 is suitable only when independent-frame sampling is justified. The program does not automatically estimate correlation times, remove equilibration, or model dependencies between windows. Exchange-coupled windows need a resampling design that accounts for their dependencies; independent window resampling is not sufficient.

Each replicate recomputes means, variances/covariances, skewness, and, when enabled and selected by the threshold, skewed-distribution EM fits. It then reoptimizes MBAR and evaluates the same PMF points. The normal/skewed model decision is repeated; selection counts and fractions per window are recorded.

Every bootstrap replicate initializes MBAR's `flist` from the converged original-data calculation (replicate 0), in metadata window order. This same fixed coefficient vector is copied for every replicate, not replaced by the preceding replicate's result. The original calculation and non-bootstrap runs retain the usual initialization. Only the MBAR starting coefficients are reused; the resampled distributions and their normalization are recomputed. This does not initialize EM distribution parameters.

The discrete sampling points `xlist` are chosen **once from the original calculation**, following the normal priority rules, including explicit `-x` if supplied. Every replicate reuses exactly those coordinates. Uncertainty is therefore conditional on that network/discretization; uncertainty from regenerating the network is not included.

Replicates run sequentially. Each uses the existing MPI and/or CuPy calculation paths when enabled; there is no additional replicate-level parallelism. Random draws are indexed by seed, replicate, and original metadata index rather than rank, with separate fitting and block-sampling streams. Changing rank count does not change those draws, although floating-point reductions may differ slightly.

#### Density threshold and common support

In distribution-model MBAR, the threshold is applied to the same target density used in PMF evaluation, **before dividing by the bias denominator**:

$$
\begin{aligned}
P_{\mathrm{model}}(\boldsymbol{s}) &= \sum_i p_i(\boldsymbol{s})c_i,\\
\operatorname{valid}(\boldsymbol{s}) &\iff
P_{\mathrm{model}}(\boldsymbol{s})>\texttt{pmfDensityMin}.
\end{aligned}
$$

The density must be strictly greater than the threshold. Thus, with the default `0`, a density of exactly zero is always invalid. No finite high-energy sentinel is used. This normalized density depends on `xlist`, so a positive threshold is not a universal density in physical units; inspect its scale for the chosen discretization. `distmin` remains the separate per-window cutoff in direct-sample mode.

For bootstrap statistics, a point must pass the density condition in **the original calculation and every replicate**. This common region is determined after all replicates and is fixed across every reference calculation and statistic. Points outside it have NaN in all five PMF/statistics columns. `n_valid` reports the number of valid bootstrap replicates only, excluding the original; consequently, it can equal `bootstrapN` even if the original point is invalid.

If any calculation has no valid PMF points, or the final common region is empty, the run fails. Negative or nonfinite densities, invalid bias denominators, and numerical errors also cause errors. MBAR optimizer failure is handled by `chkMBARconvQ`; failed replicates are not silently dropped or redrawn.

#### Three PMF reference choices

| `bootstrapReference` | Reference used |
|---|---|
| `'minimum'` | Find the valid minimum location in the **original** PMF and use that same evaluation-point index for the original and every replicate. Ties use the first index. It is not each replicate's own minimum |
| `'mean'` | Subtract each calculation's arithmetic mean PMF over the **same common valid evaluation-point set**; no density or quadrature weighting |
| `'point'` | Subtract each calculation's PMF at `bootstrapReferenceIndex`, a zero-based `-p` row index |

The fixed minimum or specified point must be valid in the original and every replicate; otherwise the run fails rather than changing the reference. Mean reference means the mean **of PMF values**, not PMF at the average coordinate.

For aligned replicate values $\Delta F_b(\boldsymbol{s})$, the reported standard error (`bootstrap_se`, sample standard deviation with `ddof=1`) is:

$$
\begin{aligned}
\overline{\Delta F}(\boldsymbol{s}) &=
\frac{1}{B}\sum_{b=1}^{B}\Delta F_b(\boldsymbol{s}),\\
\mathrm{SE}_{\mathrm{boot}}(\boldsymbol{s}) &=
\sqrt{\frac{1}{B-1}\sum_{b=1}^{B}
\left(\Delta F_b(\boldsymbol{s})-\overline{\Delta F}(\boldsymbol{s})\right)^2}.
\end{aligned}
$$

It is **not divided by $\sqrt{B}$**. The mean and 2.5th/97.5th percentiles are computed from the $B$ bootstrap replicates, not from the original calculation. Percentiles use NumPy's default linear interpolation. The interval is a pointwise percentile interval, not a simultaneous 95% confidence band for the whole surface. A fixed reference point has zero reported uncertainty by construction, not because its absolute free energy is known.

#### Outputs and failure records

The new `bootstrapOutput` directory contains:

| File | Contents |
|---|---|
| `summary.csv` | Headered columns `CV1, ..., CVdim, pmf_original, bootstrap_mean, bootstrap_se, ci95_low, ci95_high, n_valid, common_valid` |
| `xlist.csv` | Headerless, fixed discrete sampling points actually used |
| `status.json` | Status/progress, seed, normalized settings as Python representations, block method, NumPy version, MPI size, script SHA-256, window information, reference/common-point indices, and model-selection counts/fractions |
| `replicates.npz` | Optional arrays `points`, `raw_pmfs`, `aligned_pmfs`, `valid`, and `common_valid`. PMF row 0 is original; rows 1 through B are replicates. Raw PMFs precede reference subtraction |
| `rank_<rank>_failure.json` | On failure: rank, replicate number (0 is original), seed, and error |

`common_valid` is 1 or 0. In `aligned_pmfs`, every point outside the common region is NaN; `valid` preserves each calculation's original validity mask. After success, the ordinary `-o` file contains the **original PMF aligned to the selected bootstrap reference**, with NaN outside common support, and `MBARweight.csv` contains the original coefficients. `exportxlist=True` also writes the fixed points to `-ox`.

During bootstrap, statistics CSV and EM auxiliary output are suppressed **including for the original fit**, regardless of `exportSDinfo`; trajectories are read once and retained for resampling. No temporary resampled trajectory files are created. The new results directory must not exist; ordinary output paths must be distinct, outside that directory, and must not overwrite input files. The ordinary `-o`, weight, and enabled `-ox` outputs can still replace files from earlier runs after successful calculations.

Only `status: "complete"` means the whole run succeeded. An MPI worker failure can leave the root's status as `"running"` when MPI aborts; inspect failure records and process exit status as well. Errors stop the run without retrying. Prior outputs are not deleted, and partial results can remain after failures, particularly during final file writing. Progress metadata is not a restart/checkpoint mechanism.

Memory includes retained trajectories on each MPI rank and approximately `(B + 1) * number_of_evaluation_points` PMF values on root, in addition to MBAR matrices. Bootstrap estimates finite-sample uncertainty under the chosen resampling/model assumptions. It does not certify equilibration, detect unsampled states reliably, or quantify distribution-model bias.

## 8. Output files

With `exportLikelihoodQ True`, `likelihood.csv` in the working directory contains
three columns without a header: trajectory path, normal log-likelihood, and
modified skew-normal log-likelihood. Values are **sums** over the same trajectory
samples, in the original CV coordinates; the skew-model value includes the
coordinate-transform Jacobian. The normal model uses the existing estimated
variance/covariance (`ddof=0` in 1D and `ddof=1` in higher dimensions), not a
newly optimized maximum-likelihood covariance. Periodic samples are unwrapped
using the window reference. The skew model uses the same modified CDF expression
and approximation setting as the existing EM model.

The option does not change the model chosen for MBAR. When a skew model is not
available, it is fitted separately for this comparison, even if skew models are
disabled for MBAR. Additional fitting can be expensive; failure of all EM trials
terminates the calculation. When importing statistics, the trajectory is read
again to evaluate the saved normal model and loaded skew parameters.
Standard output identifies saved-model evaluation and additional fitting by
window. Missing trajectories and invalid models are errors.

With `importSDinfo=True`, `chkSkewnessQ=True`, and `SkewNormalDistQ=True`,
the loaded skew parameters are used regardless of the skewness threshold, with
no JSON verification. Normal fallback parameters are also evaluated as saved;
ensure the saved parameters represent the intended model and the trajectory,
reference, and periodic settings match the original fit. When the settings do
not load skew parameters, a separate diagnostic fit is used and is not saved to
the statistics CSVs. Missing required CSV files or window entries are errors.

With bootstrap, only the original, non-resampled dataset is exported; replicates
are not included. `likelihood.csv` is overwritten if it already exists, but it
must not be an input, statistics file, or another output. The file is written
before the subsequent MBAR/bootstrapping completes. When this option is enabled,
an EM auxiliary path that would overwrite its trajectory is instead written to
the trajectory path with `.qlist` appended.

Outputs are generally headerless, comma-separated files. Existing PMF, weight, and statistics files are overwritten. Only auxiliary outputs from skewed-distribution fitting rename existing files to numbered backups first.

| Output | Contents and conditions |
|---|---|
| `-o` destination; default `MBAR_PMF.csv` | `coordinate1, ..., coordinate_dim, PMF`, in `-p` order |
| `./MBARweight.csv` | In ordinary MBAR, `UI.filename` (trajectory filename) and internal coefficient `f_i`, in metadata order |
| `./MBARgraph.json` | Created if `reuseMBARgraphQ=True` and absent; otherwise the existing graph is read without modification |
| `-ox` destination; default `xlist.csv` | `dim` columns of discrete sampling points for optimization, when `exportxlist=True` in MBAR mode |
| `ave.csv`, `cov.csv` | Written when `exportSDinfo=True` in MBAR mode |
| `skewness.csv`, `kurtosis.csv` | Also require `chkSkewnessQ=True` |
| `xi.csv`, `eta.csv`, `Psi.csv`, `Omega.csv`, `SQ.csv` | Also require both `chkSkewnessQ=True` and `SkewNormalDistQ=True` |
| Auxiliary fitting files | Input path with every occurrence of `step` replaced by `qlist`; mean-centered, `SQ`-transformed sample coordinates |

### PMF and internal coefficients

- Ordinary MBAR without bootstrap subtracts the minimum over valid evaluation points. Bootstrap uses the selected reference in Section 7.8. Neither output is an absolute free energy.
- A target density at or below `pmfDensityMin` produces NaN, not the former finite sentinel `1.0e30`. If every point is invalid, the run fails instead of writing a flat zero PMF. In direct-sample mode, the threshold applies to the target sample count weighted by $1/N_i$, not $P_{\mathrm{model}}$; bootstrap does not support that mode.
- Invalid points are excluded from the reference minimum and reported with a warning. Finite, valid PMF values are required at all remaining points.
- The second column of `MBARweight.csv` is not a probability. Coefficients are shifted so that $\max_i f_i=0$.
- Both serial and MPI calculations use the original metadata row order. After MPI gathering, windows are sorted by their original index before broadcasting, calculation, statistics output, and weight output.
- The first column has changed from an integer index to the trajectory filename supplied in the metadata. Filenames containing commas are CSV-quoted. The file is read as initial values only when `reuseMBARweightQ=True`; external tools that treat all columns as numeric must be updated. There is no header.

### Statistics CSV format and location

Each row has the form:

```text
trajectory_file_path, numeric_value1, numeric_value2, ...
```

Saving and reloading use the same settings and data definitions.

| CSV | Restored type and meaning in one dimension | Restored type and meaning in two or more dimensions |
|---|---|---|
| `ave.csv` | Mean vector of length 1 | Mean vector of length `dim` |
| `cov.csv` | Scalar **standard deviation $\sigma$**, not variance | `dim`-by-`dim` covariance matrix |
| `skewness.csv`, `kurtosis.csv` | Scalars | Scalars |
| `xi.csv` | Location vector of length 1 | Location vector of length `dim` |
| `eta.csv` | Scalar | Vector of length `dim` |
| `Psi.csv`, `Omega.csv` | Scalar model parameters | `dim`-by-`dim` model matrices |
| `SQ.csv` | 1-by-1 matrix, $\begin{bmatrix}\sigma^{-2}\end{bmatrix}$ | `dim`-by-`dim` coordinate transformation matrix |

- Vectors are stored in component order and matrices in NumPy `flatten()` order. `xi`, `eta`, `Psi`, and `Omega` retain the existing implementation's coordinate system and definitions.
- Both saving and reloading use **the directory of the first window's trajectory file in the metadata**. Rows for all windows are collected there. A filename without a directory component uses the working directory, not the filesystem root. There is no separate CLI option for the statistics directory.
- Required files follow the output conditions above: two files for normal models without skewness checking, four with skewness checking, and nine when skewed models are also enabled. Unused extra CSV files are not read. `SkewNormalDistQ=True` alone does not enable skewed distributions.
- Keys are converted to absolute, normalized paths relative to the working directory, with symbolic links resolved. Relative and absolute paths to the same file can match. When using relative keys from older CSV files, retain the working directory used when saving.
- Existing numeric definitions are preserved. The older `[number]` notation in one-dimensional `SQ.csv` is accepted; new files write plain numeric entries without brackets. If an older version saved CSV files in the last window's directory, **move the complete required set to the first window's directory**. Other directories are not searched automatically.
- Missing required files or metadata keys, duplicate normalized keys, wrong column counts, nonnumeric or nonfinite values, invalid standard deviations or covariances, and similar errors identify the offending input and terminate with exit code 1. There is no automatic fallback to trajectory reanalysis.
- **One-dimensional calculations (`dim=1`) and Umbrella Integration (`calcUmbrellaIntegration=True`) are test modes and do not reload statistics.** Specifying `importSDinfo=True` produces a warning, disables it, and continues by calculating statistics from the original trajectories. Under MPI, only root prints the warning. Statistics CSV files are not read, but trajectories and force constants are still required. `exportSDinfo` is not changed; UI still does not call the statistics-output path.
- Ordinary MBAR with at least two dimensions can reuse statistics with `importSDinfo=True`; missing required files or keys remain errors. Raw `data` are not saved, so combining reloads with multidimensional, non-UI `normalMBARQ=True` terminates with an explanation of the missing information.

## 9. Precautions and troubleshooting

### 9.1 Auxiliary files written during skewed-distribution fitting

**If an auxiliary-output destination already exists, it is automatically renamed to a numbered backup.**

Fitting constructs the output path using:

```text
input_path.replace("step", "qlist")
```

- If the output exists, the script searches `output_filename.back1`, `.back2`, and so on, and renames the existing file to the first unused number before writing the new auxiliary file. Example: `qlist0.dat.back1`.
- Existing backups are never overwritten. Directories and broken symbolic links at a backup path also count as occupied numbers.
- Renaming logs `Backup: original_path -> backup_path`. Rename or write failures stop execution with an exception. If writing fails after a successful rename, the old contents remain in the backup.
- If the input path contains no `step`, **the input trajectory itself is renamed to `.backN`, and transformed coordinates are written to the original input path**. Original data remain in the backup, but rerunning with the same input path no longer reads the original trajectory. Restore the original trajectory before recalculating. Extensions such as `.back1` are not normal supported input extensions.
- Occurrences of `step` in directory names are replaced too.
- Writing fails if the resulting output directory does not exist.
- Auxiliary contents are comma-separated, but the input extension is retained. A `.dat` auxiliary file is not necessarily whitespace-delimited.
- Setting `exportxlist=False` or `exportSDinfo=False` does not disable this output.

Exception: `bootstrapQ=True` explicitly suppresses EM auxiliary files for both the original fit and all refits, and does not write statistics CSV files.

For example, `./data/step0.dat`, whose directory name contains no `step`, produces `./data/qlist0.dat`. An existing `qlist0.dat` is moved to the first available `.backN` path. This backup mechanism applies only to B01 auxiliary outputs, not PMF, weight, or statistics files. Avoid simultaneous writes by multiple processes to the same destination.

### 9.2 Configuration combinations and numerical issues

| Symptom or condition | What to check |
|---|---|
| Error reporting missing CuPy | For CPU execution, set both `usecupyQ` and `dist_ApproxQ` to `False` |
| Attribute error for `Temp`, `k_B`, or `N_A` | Add all three settings to the configuration |
| `networkx` import error | Install it, or disable MST-based generators and use explicit `-x` points or the evaluation points |
| Dimension mismatch or matrix-product error | Trajectories need `dim` columns after removing the first column; discrete sampling points need `dim` columns; force constants need a `dim`-by-`dim` matrix |
| Singular matrix, NaN, complex values, or logarithm/square-root warnings | Check zero variance, insufficient samples, linear dependence, excessive force constants, and density/exponential underflow or overflow |
| Skewed distributions are not used | Both `SkewNormalDistQ=True` and `chkSkewnessQ=True` are required; model CSV files are saved and loaded only when both are enabled |
| One-dimensional `SQ` and normalization | Fixed under B03: $\mathrm{SQ}=\begin{bmatrix}\sigma^{-2}\end{bmatrix}$ transforms mean-centered coordinates |
| Parallel settings for Umbrella Integration | Integration is always serial; the non-MPI `comm` initialization issue was fixed under B02 |
| Statistics CSV files cannot be found | Check the first window's directory and the required set of 2, 4, or 9 files for the current settings; move older files from the last window's directory if needed |
| Optimization failure | MBAR `success=False` terminates by default; `chkMBARconvQ=False` warns and continues only for a valid finite solution. EM skips that initial-value trial with a warning; inspect the status/message and input data |
| EM does not converge within `whileNmax` iterations | Skip that trial with a warning and try the next initial value. Terminate if no trial converges |
| PMF contains NaN | Check `pmfDensityMin`, density underflow, and coverage; bootstrap also excludes points not valid in the original and all replicates |
| Bootstrap has no common support or an invalid reference | Inspect all runs' density coverage and the chosen threshold/reference; no failed replicates are silently omitted |

B08 and B10 standardize failure handling as follows:

- SciPy optimizations in MBAR and EM check `success`. MBAR failures terminate by default; `chkMBARconvQ=False` allows continuation with a warning. Accepted results must have the expected shape and finite solution, objective, and gradient.
- Both the initial and subsequent EM xi optimizations use an analytic gradient, in one and multiple dimensions and on CPU and GPU. With $\boldsymbol{a}=\boldsymbol{\xi}_{\mathrm{ini}}+\Delta\boldsymbol{a}$ (`a = ini_xi + da`), the gradient is $n\left[B^{-1}(\boldsymbol{a}-\bar{\boldsymbol{x}})+P\boldsymbol{a}-\boldsymbol{v}_{PX}+\boldsymbol{s}\right]$, where $\boldsymbol{v}_{PX}$ denotes the code variable `PX` (scalar division and multiplication in one dimension). The dependence of the profiled covariance $B$ on $\boldsymbol{a}$ cancels in this derivative. This avoids finite-difference cancellation for large sample counts; it does not guarantee convergence. The objective, tolerances, coordinate transformation, and periodicity handling are unchanged.
- In EM, an unsuccessful xi optimization or reaching `whileNmax` without convergence skips only that initial-value trial. Warnings include the window, MPI rank, trial index (0 is the full-data mean), initial `ini_xi`, and failure reason. This applies to ordinary and bootstrap fits, on CPU and GPU. The model with the highest likelihood among converged trials is retained; failed trials' partial results are not used. If every trial fails, the entire calculation terminates. Bootstrap replicates themselves are never skipped.
- Nonfinite EM likelihoods, expectations, covariances, or final models, invalid covariances, malformed successful optimizer results, and other errors remain fatal rather than being skipped. Convergence on the last permitted update succeeds.
- The EM convergence criterion avoids division by zero. Two zero likelihoods converge; an initially zero likelihood followed by a nonzero value continues updating. NaN and Inf are not mistaken for convergence.
- Bare `exit()` calls for missing inputs, malformed settings, unspecified dimensions, mismatched reference-coordinate dimensions, unsupported extensions, and similar errors have been replaced by explanatory error exits. Successful `--help` still returns exit code 0.
- During CLI MPI execution, an error exit or exception on any rank is reported, and multiple-rank runs call `MPI.COMM_WORLD.Abort(1)` to stop all ranks rather than leaving others waiting.
- Weights and PMF are written only after checking the MBAR optimization result and PMF finiteness. Statistics CSV files or auxiliary files created before an error may remain. Outputs from earlier runs are not automatically deleted either.

Successful convergence does not itself establish scientific validity. B09's finite zero-density sentinel has been removed: density-threshold exclusions are represented explicitly by NaN, distinct from numerical failures.

### 9.3 Before calculating

- Use preprocessed data and verify sufficient overlap between windows.
- Check that evaluation points and discrete sampling points appropriately cover the target region.
- Keep coordinate units consistent with `K` and the units of `Temp*k_B*N_A`.
- Create output directories and check which existing files will be overwritten.
- Account for memory use: `normalMBARQ=True` retains all samples.
- Even ordinary mode allocates density and bias matrices proportional to `number of windows * number of optimization points`. MPI distributes these matrices to every rank.
- MST-based methods construct a graph over all window pairs, increasing cost for large numbers of windows.
- Test combinations such as one-dimensional, periodic, MPI, GPU, and statistics-reload modes on small known examples before production calculations.

## 10. Reproducibility and citation

### Reproducibility

Python's `random` module is used for skewness subsampling and EM initial-value selection. There is no dedicated random-seed setting or CLI option. To manage reproducibility, record the script, inputs, dependency versions, parallel configuration, and random-number handling.

### Citation and license

Author: `Yuki Mitsuta (Osaka Metropolitan Univ.)` mitsutay[at]omu.ac.jp

Program license: MIT

The full license text is in [LICENSE](./LICENSE).

**When using this software or method, cite "Yuki Mitsuta et al., manuscript submitted."** Update this citation with the final bibliographic information when it becomes available.

This work uses the MBAR optimization method based on the FastMBAR objective function. See the FastMBAR reference for details.

References:

1. **This method / software:** Yuki Mitsuta et al., manuscript submitted.
2. **MBAR:** Shirts, M. R.; Chodera, J. D. Statistically Optimal Analysis of Samples from Multiple Equilibrium States. *J. Chem. Phys.* **2008**, *129* (12), 124105. DOI: [10.1063/1.2978177](https://doi.org/10.1063/1.2978177).
3. **FastMBAR:** Ding, X.; Vilseck, J. Z.; Brooks, C. L. Fast Solver for Large Scale Multistate Bennett Acceptance Ratio Equations. *J. Chem. Theory Comput.* **2019**, *15* (2), 799-802. DOI: [10.1021/acs.jctc.8b01010](https://doi.org/10.1021/acs.jctc.8b01010).
4. **Skewed distributions / EM:** Mondal, S.; Arellano-Valle, R. B.; Genton, M. G. A Multivariate Modified Skew-Normal Distribution. *Stat. Pap.* **2024**, *65* (2), 511-555. DOI: [10.1007/s00362-023-01397-1](https://doi.org/10.1007/s00362-023-01397-1).
5. **Umbrella Integration:** Kästner, J.; Thiel, W. Bridging the Gap between Thermodynamic Integration and Umbrella Sampling Provides a Novel Analysis Method: "Umbrella Integration." *J. Chem. Phys.* **2005**, *123* (14), 144104. DOI: [10.1063/1.2052648](https://doi.org/10.1063/1.2052648).
6. **CDF approximation:** Bhaduri, R. K.; Jennings, B. K. Note on the error function. *American Journal of Physics* **1976**, *44* (6), 590-592.
