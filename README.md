<!--
SPDX-FileCopyrightText: Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sionna RT Reflectivity

Ray-based modeling of electromagnetic scattering and blockage by objects at radio frequencies, using geometrical optics (GO) and the Uniform Theory of Diffraction (UTD). This project extends the TensorFlow-based Sionna RT v0 codebase for wireless propagation and integrated sensing and communication (ISAC).

Curved objects are represented by triangular planar facets. The diffraction geometry supports both convex and concave edges. The choice of discretization affects the predicted electromagnetic response.

The project considers both backscattering and forward scattering, including the shadow/blockage region. The modeling approach and its validation for cylinders, spheres, and vehicles are described in [1](#references).

**Possible applications**

- **Radar sensing and ISAC** — simulating radar echoes from vehicles and other extended targets, including their distribution in delay and Doppler.
- **Vehicular communications** — simulating multipath propagation in traffic scenarios, including paths created by scattering from vehicles and their surroundings.
- **Shadowing and blockage** — modeling the field behind obstacles and studying forward-scatter radar scenarios.

## Examples

- [Cylinder](examples/scattering/cylinder.ipynb): scattering and shadow fields for a faceted cylinder, compared with a 2D analytical solution.
- [Sphere](examples/scattering/sphere.ipynb): scattering and shadow fields for a faceted sphere, compared with the analytical PEC sphere solution.
- [Street canyon](examples/outdoor/simple_street_canyon.ipynb): moving vehicles in a built-in outdoor scene, with delay–Doppler plots.

### Street Canyon demo

Three moving cars at 5.9 GHz, with a stationary receiver (RX1) and a receiver mounted on Car 3 (RX2). Both images show snapshot 0.

<table>
  <tr>
    <th>Scene and propagation paths</th>
    <th>Delay–Doppler maps</th>
  </tr>
  <tr>
    <td><a href="examples/outdoor/figures/street_canyon_scene.png"><img src="examples/outdoor/figures/street_canyon_scene.png" width="260" alt="Three cars and propagation paths between TX and RX1"></a></td>
    <td><a href="examples/outdoor/figures/street_canyon_delay_doppler.png"><img src="examples/outdoor/figures/street_canyon_delay_doppler.png" width="480" alt="Delay–Doppler maps for RX1 and RX2 with vehicle contributions outlined"></a></td>
  </tr>
</table>

[Notebook](examples/outdoor/simple_street_canyon.ipynb) · [Channel evolution](examples/outdoor/figures/street_canyon_channel_evolution.png) · [Animation (MP4)](examples/outdoor/pics/street_canyon.mp4)

## Modeling capabilities

As in Sionna RT, the ray tracer models line-of-sight propagation, specular reflection, diffuse scattering, and Doppler shifts due to motion.

**Vertex diffraction.** Standard wedge UTD is derived for infinitely long edges. When applied to finite edges, the edge-diffracted ray alone introduces discontinuities where its diffraction point reaches an endpoint. Vertex UTD adds the endpoint contributions needed to obtain a continuous combined field through these transitions [2](#references). Faceted representations often contain finite edges with lengths comparable to the wavelength, making vertex diffraction essential for modeling their response.

**Double edge diffraction.** Applying the single-edge UTD coefficient twice is insufficient in overlapping transition regions. A uniform double-diffraction formulation requires a joint transition function and slope contributions that can become comparable to the leading contribution in these regions [3](#references).

**Mixed diffraction.** Additional edge–vertex and vertex–edge interactions extend the double-diffraction model. These include configurable approximations for the shadow region, as discussed in [1](#references).

Edge diffraction supports both convex and concave edges.

Second-order paths can involve both a target and its surroundings. For example, a path can reflect off a building and then diffract at an edge or vertex of a vehicle.

**Transmission (limited support).** The solver models transmission through configured surfaces for direct paths and selected edge- and vertex-diffracted paths.

## Installation

Use a separate Python 3.11 environment: this modified distribution retains the package and import name `sionna`.

For example, with Mamba on Linux:

```bash
mamba create -n sionna_reflectivity -c conda-forge python=3.11 pip llvm=23
mamba activate sionna_reflectivity
git clone https://github.com/AinurZiga/sionna-RT-reflectivity.git
cd sionna-RT-reflectivity
python -m pip install -e .
```

Python dependencies are specified in `setup.cfg`. CPU execution requires LLVM; GPU execution requires a working CUDA environment. The example notebooks contain an optional LLVM configuration block for installations that need an explicit library path or encounter a TensorFlow/LLVM conflict.

## Edge–vertex diffraction table

To run the full second-order diffraction in the sphere notebook, generate the EV table once from the repository root:

```bash
python tools/generate_ev_table.py
```

## References

1. A. Ziganshin, E. M. Vitucci, W. Kotterman, R. S. Thomä, C. Schneider, and V. Degli-Esposti, “Ray-Based Simulation of Scattering from Discretized Curved Bodies for Vehicular and ISAC Applications,” *IEEE Open Journal of Antennas and Propagation*, vol. 7, pp. 1760–1771, 2026. [DOI](https://doi.org/10.1109/OJAP.2026.3717211) · [arXiv](https://arxiv.org/abs/2604.05991).
2. M. Albani, F. Capolino, G. Carluccio, and S. Maci, “UTD Vertex Diffraction Coefficient for the Scattering by Perfectly Conducting Faceted Structures,” *IEEE Transactions on Antennas and Propagation*, vol. 57, no. 12, pp. 3911–3925, 2009. [DOI](https://doi.org/10.1109/TAP.2009.2027455).
3. M. Albani, “A Uniform Double Diffraction Coefficient for a Pair of Wedges in Arbitrary Configuration,” *IEEE Transactions on Antennas and Propagation*, vol. 53, no. 2, pp. 702–710, 2005. [DOI](https://doi.org/10.1109/TAP.2004.841289).

## Citation

If you use Sionna RT Reflectivity in your research, please cite the following paper.

```bibtex
@article{ziganshin2026ray,
  author  = {Ziganshin, Ainur and Vitucci, Enrico M. and Kotterman, Wim
             and Thom{\"a}, Reiner S. and Schneider, Christian
             and Degli-Esposti, Vittorio},
  title   = {Ray-Based Simulation of Scattering from Discretized Curved Bodies
             for Vehicular and {ISAC} Applications},
  journal = {IEEE Open Journal of Antennas and Propagation},
  year    = {2026},
  volume  = {7},
  pages   = {1760--1771},
  doi     = {10.1109/OJAP.2026.3717211}
}
```

## License

Based on [Sionna](https://github.com/NVlabs/sionna) by NVIDIA and the Sionna contributors. Distributed under the [Apache License 2.0](LICENSE).
