# Hofstadter TB

A compact Python implementation for zero-field and Hofstadter-band calculations
of general two-dimensional multi-orbital tight-binding models. The magnetic
Hamiltonian uses the analytic oblique-gauge expression developed in the
companion work ([arXiv:2609.05646](https://arxiv.org/abs/2609.05646)).

## Features

- General two-dimensional Bravais lattices and orbital embeddings
- Direct import of Wannier90 `seedname_tb.dat` models
- Real or complex hopping amplitudes
- Automatic real-space Hermiticity validation
- Real-space lattice and Brillouin-zone plots
- Zero-field band structures
- Magnetic bands at a selected rational flux
- Hofstadter spectra over a flux interval
- Wannier diagrams with gap-size coloring
- A linked interactive spectrum/Wannier figure

## Requirements

- Python 3.11 or newer
- NumPy
- Matplotlib

Install the dependencies with

```bash
python3 -m pip install numpy matplotlib
```

## Quick start

Each model is stored in a TOML file. Run the commands from this directory:

```bash
cd hofstadter_tb
```

The repository includes square, triangular, honeycomb, Kagome, QWZ,
topological flat-band, imbalanced-bipartite flat-band (IBF), and Wannier90
example inputs. Pass the desired TOML file to any command:

```bash
python3 model.py example_triangular.toml
python3 band.py example_triangular.toml
python3 hofstadter.py example_triangular.toml
```

If the file name is omitted, the programs read a local `model.toml` if one is
provided by the user.

### 1. Define the lattice and hopping model

The primitive lattice vectors are Cartesian coordinates:

```toml
name = "graphene"

a1 = [+0.5, 0.8660254037844386]
a2 = [-0.5, 0.8660254037844386]
```

Orbital positions are fractional coordinates in the primitive-vector basis,

$$
\boldsymbol{\tau}_\alpha
= \xi_1^\alpha \mathbf a_1 + \xi_2^\alpha \mathbf a_2,
$$

and orbital indices start from zero:

```toml
tau = [
  [0.3333333333333333, 0.3333333333333333],
  [0.6666666666666666, 0.6666666666666666],
]
```

Each hopping line contains

```text
j  alpha1  alpha2  ell1  ell2  Re(t)  Im(t)
```

and represents the Wannier90-style matrix element

$$
h_{\mathtt{alpha1},\mathtt{alpha2}}(\mathbf R)
=\langle \mathbf 0,\mathtt{alpha1}|H|\mathbf R,\mathtt{alpha2}\rangle,
\qquad
\mathbf R=\mathtt{ell1}\,\mathbf a_1+\mathtt{ell2}\,\mathbf a_2.
$$

Thus `alpha1` is the orbital in the bra reference cell, while `alpha2` is
the orbital in the ket cell displaced by `ell1*a1 + ell2*a2`:

```toml
hopping = '''
0  0  1   0  0  -1.0  0.0
1  1  0   0  0  -1.0  0.0
'''
```

Both `j` and the orbital indices start from zero. Every hopping must have its
Hermitian partner,

```text
(alpha1, alpha2, ell1, ell2, t)
    <->
(alpha2, alpha1, -ell1, -ell2, conjugate(t)).
```

Invalid or duplicate hopping channels are rejected before any calculation.

Inputs written for the earlier convention
`<R, alpha1 | H | 0, alpha2>` can be converted without changing the physical
model by replacing every row

```text
(alpha1, alpha2, ell1, ell2, t)
```

with

```text
(alpha2, alpha1, ell1, ell2, conjugate(t)).
```

### Import a Wannier90 model

Wannier90 can write the lattice vectors, Hamiltonian matrix elements, and
position-operator matrix elements together in `seedname_tb.dat` by setting
`write_tb = true`. To import that file directly, replace the manual `a1`, `a2`,
`tau`, and `hopping` fields with

```toml
name = "MoS2_22band"

band_path = '''
G   0.0   0.0
K   0.3333333333333333   0.3333333333333333
M   0.5   0.0
G   0.0   0.0
'''
n_k = 100

[wannier90]
tag = "MoS2"

[hofstadter]
mode = "spectrum"

[hofstadter.spectrum]
flux_min = -0.3
flux_max = 0.3
q_max = 67
k_mesh = [6, 6]
```

Here `tag = "MoS2"` reads `MoS2_tb.dat` from the directory containing the
TOML file. A relative path is also accepted, for example
`tag = "wannier/MoS2"`. The calculation controls (`band_path`, `n_k`, and all
`[hofstadter]` tables) remain in the TOML file, but manual lattice, embedding,
and hopping fields must be omitted. A complete editable input is provided in
`template_wannier90.toml`.

The importer follows the
[official Wannier90 file format](https://wannier90.readthedocs.io/en/latest/user_guide/wannier90/files/#seedname-tb-dat):

- `a1` and `a2` are obtained from the first two lattice vectors. Their plane is
  represented in an intrinsic two-dimensional Cartesian frame, so the input
  slab need not be aligned with the Cartesian xy plane.
- Orbital embeddings are the fractional in-plane coordinates of the real
  diagonal elements of
  $\langle 0m|\mathbf r|0m\rangle$ from the `R = (0,0,0)` position block.
- Hoppings are the Wannier90 matrix elements
  $\langle 0m|H|Rn\rangle$. Wigner-Seitz degeneracies are included.
- If the companion `seedname_wsvec.dat` exists, its orbital-dependent
  shortest-image translations are applied automatically, including the
  equal-weight average over degenerate shortest images.
- Matrix elements with magnitude at or below `1e-12` eV are treated as
  numerical zeros. Override this with, for example,
  `hopping_tolerance = 1e-9` inside `[wannier90]`.

The present code is two-dimensional. A significant hopping with a nonzero
third lattice coordinate is rejected. For a nominally isolated slab with tiny
residual coupling across the vacuum, choose an appropriate
`hopping_tolerance` explicitly.

### 2. Plot the lattice and Brillouin zone

```bash
python3 model.py model.toml
```

This saves two figures in `figure/`:

- `<name>_lattice.png`
- `<name>_brillouin_zone.png`

The Brillouin-zone figure contains both the Wigner-Seitz Brillouin zone and
the reciprocal-cell parallelogram spanned by `b1` and `b2`.

### 3. Calculate zero-field bands

Set a path in reciprocal fractional coordinates,
$\mathbf k=k_1\mathbf b_1+k_2\mathbf b_2$:

```toml
band_path = '''
G   0.0                 0.0
K   0.3333333333333333 -0.3333333333333333
M   0.5                 0.0
G   0.0                 0.0
'''

n_k = 100
```

Then run

```bash
python3 band.py model.toml
```

The numerical bands are saved in `data/<name>_band.dat`, and the plot is saved
in `figure/<name>_band.png`.

## Hofstadter calculations

The active calculation is selected by

```toml
[hofstadter]
mode = "band"       # or "spectrum"
```

Optionally set `omp_num_threads = 6` in `[hofstadter]` to override the BLAS/OpenMP
thread count while running `hofstadter.py`, for either mode. Omit this key for
the default `None`, which leaves the calling environment's settings unchanged.
An explicit positive integer requires `threadpoolctl`
(`python3 -m pip install threadpoolctl`); the previous thread limits are restored
after the calculation. Only `example_mos2.toml` enables this override by default.

Optionally set `dpi = 500` in `[hofstadter]` to control the resolution of PNG
files produced by `hofstadter.py` (magnetic bands, spectrum, band ranges, and
Wannier diagram). The value must be a positive integer and defaults to `500`
when omitted. It does not change the numerical data or interactive HTML.

For a single magnetic-band calculation, use a signed integer `p` and a positive
integer `q`. A spectrum calculation uses the signed interval from `flux_min`
to `flux_max`.

### Magnetic bands at one rational flux

For $\Phi/\Phi_0=p/q$, use

```toml
[hofstadter.band]
p = 1
q = 7

# k = k1*P1 + k2*P2, with P1 = b1/q and P2 = b2
k_path = '''
0.2  0.0
0.2  1.0
1.0  1.0
'''

n_k = 80
```

The integer `p` may be positive, zero, or negative, while `q` must be positive;
`abs(p)` and `q` must be coprime. Use `p = -1` for flux $-1/q$. Set
`mode = "band"`, then run

```bash
python3 hofstadter.py model.toml
```

The band data are written to `data/`, and the magnetic-band plot is written to
`figure/`.

### Hofstadter spectrum and Wannier diagram

Set `mode = "spectrum"` and specify

```toml
[hofstadter.spectrum]
flux_min = -0.3
flux_max = 0.3
q_max = 67
k_mesh = [6, 6]

# Optional: denser sampling for the broader small-q bands.  The mesh decreases
# as 1/q and never goes below k_mesh.
k_mesh_q1 = [20, 20]

# Optional minimum gap shown in the Wannier diagram, in the same energy units
# as the hopping amplitudes. If omitted, the default below is used.
gap_threshold = 0.01

# Optional incremental seed from a previous compatible spectrum calculation.
# Relative paths are resolved from the model TOML file.
resume_from = "data/previous_spectrum.npz"

# Optional display windows. Omit either pair to use the full energy or
# filling range. Both bounds in a pair must be provided together.
energy_min = -1.0
energy_max = 1.0
n_min = 0.5
n_max = 1.5
```

The program evaluates every signed reduced fraction `p/q` in the requested
interval with `q <= q_max`, keeping `p` signed and `q` positive. Thus a single
run with `flux_min = -1.0` and `flux_max = 1.0` covers both field directions.
During the calculation, the terminal displays the completed fraction count and
percentage on one updating line.
The optional energy and filling windows control the displayed ranges of the
static and interactive figures. The compressed NPZ file continues to store the
complete calculated spectrum and gap data. The Wannier-diagram vertical axis
shows only integer filling ticks within the selected range.
When `resume_from` is provided, the program validates the previous NPZ and
reuses every momentum that lies on the requested target mesh. Only missing
momenta are diagonalized; all band ranges, gaps, and figures are then rebuilt
from the complete target data. Once the normal destination NPZ exists, later
runs use it instead of the original seed because it contains the most recently
completed target mesh. Output NPZ files are replaced atomically.
The momentum mesh covers the spectrally distinct magnetic Brillouin zone,

```text
k1 in [0, 1),    k2 in [0, 1/q).
```

Run

```bash
python3 hofstadter.py model.toml
```

This produces

- `data/<name>_hofstadter_flux..._spectrum.npz`: numerical spectrum and gap data
- `figure/<name>_hofstadter_flux..._spectrum.png`: Hofstadter spectrum
- `figure/<name>_hofstadter_flux..._wannier.png`: Wannier diagram
- `figure/<name>_hofstadter_flux..._interactive.html`: linked interactive figure

Open the HTML file in a web browser. Clicking a spectral gap highlights the
corresponding point $(\Phi/\Phi_0,n=r/q)$ in the Wannier diagram; clicking a
Wannier point highlights the corresponding energy gap.

Only gaps larger than `gap_threshold` are included in the Wannier diagram. If
`gap_threshold` is omitted, it defaults to

```text
0.01 * max(|hopping amplitude|)
```

The color represents the gap size, with white corresponding to zero and darker
blue corresponding to a larger gap.

## Accuracy and performance

- Increase `k_mesh` to obtain more reliable band edges and gap sizes.
- If `k_mesh_q1` is given, the spectrum uses
  `max(k_mesh, ceil(k_mesh_q1/q))` in each momentum direction.  Omitting
  it keeps the fixed `k_mesh` behavior used by older input files.
- Increase `q_max` for a denser Hofstadter spectrum.
- The magnetic Hamiltonian dimension is `q * N_orb`, so large denominators are
  more expensive. Dense batches are automatically reduced at large `q` so that
  the temporary Hamiltonian stack remains below about 256 MiB.
- Output directories are created automatically.

All energies are expressed in the same units as the hopping amplitudes.

## License

The original code and associated documentation are licensed under the
[MIT License](LICENSE).

Copyright (c) 2026 hofstadter_tb contributors.

## Citation

If you use this code in your research, please cite the companion paper:

Hao Shi, Tianyu Qiao, Wangqian Miao, Jin-Tao Jin, Quansheng Wu, and Xi Dai,
*Gauge-covariant magnetic Bloch sums for general multiorbital Hofstadter models*,
[arXiv:2609.05646](https://arxiv.org/abs/2609.05646) (2026).

```bibtex
@misc{Shi2026,
  title         = {Gauge-covariant magnetic Bloch sums for general multiorbital Hofstadter models},
  author        = {Shi, Hao and Qiao, Tianyu and Miao, Wangqian and Jin, Jin-Tao and Wu, Quansheng and Dai, Xi},
  year          = {2026},
  eprint        = {2609.05646},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mes-hall},
  doi           = {10.48550/arXiv.2609.05646},
  url           = {https://arxiv.org/abs/2609.05646}
}
```

Citation is requested as scholarly acknowledgment, not as an additional
condition of the MIT License.
