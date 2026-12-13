# TWIST: A Tool to Accurately and Efficiently Analyze Traveling Wave Solutions in Reaction-Diffusion Systems

**Vincent Lovero**

---

## 1. What is TWIST

Traveling Wave Investigation Software Tool (TWIST) is a command-line tool for the computation, continuation, and bifurcation analysis of traveling wave solutions in reaction-diffusion systems. Originally designed for high-dimensional electrophysiological models of cardiac tissue, TWIST computes dispersion curves, modulating waves, and spectra with near machine-precision accuracy.

TWIST aims to be both fast and easy to use, automating most steps in computing dispersion curves without requiring knowledge of the underlying numerical methods (detailed in `manual.pdf`).

### Capabilities

- Generate, coordinate-transform, and compile models from JSON spec files (see `example_models/`)
- Compute initial traveling waves via simulation (`radau_dg*`, `dirk*`, `iif2`) or import profiles from data files
- Refine steady traveling waves and continue them through parameter space
- Continue modulating traveling wave (relative periodic orbit) branches from Hopf bifurcations
- Compute spectra, Floquet multipliers, and bifurcation points (saddle-node, Hopf, branch point, period-doubling, and secondary Floquet bifurcations)
- Simulate computed traveling wave solutions in time
- Interactively plot dispersion curves, wave profiles, spectra, modulating wave kymographs, and simulations
- *(Optional)* Continue local ODE equilibria and limit cycles (`--with-local-continuation`)
- *(Optional / Experimental)* Initialize, refine, and continue traveling pulses (`--with-traveling-pulse`)

### CLI Overview

| Subcommand | Description |
| :--- | :--- |
| `build` | Generate C++ source and compile a model from a JSON spec file |
| `initialize` | Generate an initial traveling wave via ODE/PDE simulation |
| `import` | Import an initial wave profile (`csv`, `tsv`, `dat`, `npy`, `h5`) |
| `solve` | Refine a traveling wave, compute its spectrum, or simulate it |
| `continuation` | Continue steady traveling waves to generate dispersion curves |
| `hopf` | Continue modulating traveling wave branches from Hopf points |
| `postprocess` | Compute spectra, Floquet multipliers, and bifurcation points |
| `simulate` | Time-integrate a computed traveling wave solution |
| `visualize` | Interactively plot dispersion curves, profiles, spectra, and kymographs |
| `info` | Inspect metadata, branches, parameters, spectra, and Floquet multipliers in HDF5 outputs |
| `tools` | Manage branches (`--add-branch`, `--remove-branch`, `--rename-branch`, `--upgrade`), prune, reverse, merge, refine, or export continuation files |
| `local-continuation` | *(Optional)* Local ODE equilibrium and limit-cycle continuation |
| `initialize-pulse` | *(Optional / Experimental)* Generate an initial traveling pulse via simulation or periodic data |
| `pulse` | *(Optional / Experimental)* Refine and continue traveling pulses |

---

## 2. Building and Installing TWIST

### Dependencies

Before building TWIST, you need:

1. **git**
2. **cmake** (3.24 or later)
3. **C++20 compiler** (GCC, Clang, or Apple Clang)
4. **gfortran**
5. **make** (and optionally **ninja** for parallel builds)
6. **OpenMP**
   - **macOS**: `brew install libomp`
   - **Linux**: Usually included with the compiler, or `sudo apt install libomp-dev`
   - Alternatively, pass `--local-openmp` to `build.py` to build LLVM OpenMP locally
7. **Python 3** with `matplotlib` and `h5py` (used for visualization; `build.py` offers to install them via `pip` if missing)

### Build Instructions

The initial build takes 5–30 minutes; subsequent builds reuse cached dependencies.

#### Standard Build (`/usr/local/bin/twist`, may require `sudo`):
```bash
python3 build.py --optimized
```

#### Local Installation (`./build/bin/twist`, no `sudo` required; default on Windows):
```bash
python3 build.py --optimized --local-install
```

#### Common Build Options
- **Build mode** (one required): `--optimized`, `--debug`, `--profiling` (enables Caliper), `--small`
- **Optional features**: `--with-local-continuation`, `--with-traveling-pulse`, `--with-wave-number`, `--use-better-aux`, `--with-tests`, `--with-benchmarks`
- **Other flags**: `--local-openmp`, `--remove-git-dependencies`, `--clean-bin-folder`, `--verbose`

### Dependencies Built Automatically

`build.py` statically builds bundled archives in `external/` (GMP, FFTW, zlib) and clones/builds OpenBLAS, SuiteSparse (UMFPACK/CHOLMOD), HDF5, SymEngine, `xtgevc3`, `fmt`, `simdjson`, `ordered-map`, `argparse`, `indicators`, `magic_enum`, and Google Benchmark (plus Caliper with `--profiling` and LLVM OpenMP with `--local-openmp`).

### Verify Installation

```bash
twist --help
```

### Shell Setup & Autocompletion

If using `--local-install` (or to enable shell autocompletion and set `HDF5_USE_FILE_LOCKING=0`), source the included rc file in `zsh` or `bash`:

```bash
source .twistrc
```

*Note*: Autocompletions for `zsh` are more detailed than for `bash`.

### Output Locations

- Binary: `/usr/local/bin/twist` (or `./build/bin/twist` with `--local-install`)
- Model source & compiled libraries: `.cache/models/src`, `.cache/models/lib`
- Initial wave data: `.cache/models/init_data`
- Continuation & Hopf data: `.cache/continuation_data`
- Local continuation data: `.cache/local_continuation`
- Traveling pulse init & continuation data: `.cache/models/pulse_init`, `.cache/pulse_continuation`

### Windows & Troubleshooting

- **Windows**: Use WSL or [MSYS2](https://www.msys2.org/) (UCRT64, untested):
  ```bash
  pacman -Syu
  pacman -S git make m4 mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-gcc-fortran mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-python mingw-w64-ucrt-x86_64-python-pip mingw-w64-ucrt-x86_64-python-matplotlib mingw-w64-ucrt-x86_64-python-h5py
  ```
- **macOS "syntax error"**: Use `zsh` instead of `bash`.
- **Permission denied on `/usr/local/bin`**: Use `--local-install` or run with `sudo`.

---

## 3. Documentation & License

- See `manual.pdf` for algorithmic details and usage examples, and `example_models/` for sample JSON model definitions.
- TWIST was originally developed at UC Davis and is licensed under the GNU General Public License v3.0 (see `LICENSE`).
