<h1 align="center">HyED-PINN</h1>

<p align="center">
  <strong>Hybrid experts-decoupled and physics-informed neural network<br>
  for lithium-ion battery degradation modeling and prognosis</strong>
</p>

<p align="center">
  Jialiu Zeng, Zhiming Yang, Haitao Zhu, Yifu Chen, Tianlun Huang,<br>
  Penghui Tan, Xinyu Zhou, Mengyuan Zhou, Yun Zhang, Huamin Zhou
</p>

<p align="center">
  <em>Energy Storage Materials</em> &nbsp; <strong>86</strong>, 105002 (2026)<br>
  <a href="https://doi.org/10.1016/j.ensm.2026.105002">Journal article</a> &nbsp; · &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; · &nbsp;
  <a href="models/models.py">Model source</a> &nbsp; · &nbsp;
  <a href="#public-datasets">Datasets</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

## Overview

A single state-of-health estimate can reflect several degradation processes in a lithium-ion cell. HyED-PINN separates their contributions by representing electrochemical, thermal and mechanical behavior in parallel. The model combines the resulting field variables to estimate state of health (SOH), while physical balance equations constrain the intermediate representations.

This repository contains the PyTorch model source. Experimental data, trained weights and study-specific workflows are outside the scope of this release.

## Architecture

<p align="center">
  <a href="https://ars.els-cdn.com/content/image/1-s2.0-S2405829726001352-gr3.jpg">
    <img src="https://ars.els-cdn.com/content/image/1-s2.0-S2405829726001352-gr3.jpg" width="527" alt="HyED-PINN architecture showing the attention layer, three physical field experts, SOH readout and physics constraints">
  </a>
</p>

**Figure 3** · [Zeng et al., *Energy Storage Materials* (2026)](https://doi.org/10.1016/j.ensm.2026.105002).
**a**, Feature decoupling, field-specific experts and the joint learning objective.
**b**, Connections between the latent physical fields and candidate degradation mechanisms.

### From charging features to state of health

The [decoupling layer](models/attention.py) projects the input features through parallel attention heads and preserves the time coordinate. [Three experts](models/experts.py) receive the same representation. Each produces a pair of quantities that enters both the [physical constraints](models/physics/) and the [SOH readout](models/readout.py).

| Physical field | Latent quantities | Constraint |
| :--- | :--- | :--- |
| [Electrochemical](models/physics/electrochemical.py) | Potential $\phi$ and concentration $c$ | Potential and species transport |
| [Thermal](models/physics/thermal.py) | Temperature $T$ and heat source $Q$ | Energy balance |
| [Mechanical](models/physics/mechanical.py) | Stress $\sigma$ and force density $f$ | Mechanical equilibrium |

The shared readout maps the six quantities to a single SOH estimate. Keeping the field responses separate until this step makes it possible to examine how each varies as the cell ages. These responses are model estimates of internal states.

## Public datasets

[CALCE](https://calce.umd.edu/battery-data) &nbsp; · &nbsp;
[Oxford](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac) &nbsp; · &nbsp;
[HUST](https://data.mendeley.com/datasets/nsc7hnsg4s/2) &nbsp; · &nbsp;
[XJTU](https://doi.org/10.5281/zenodo.10963339)

## Citation

Zeng, J. et al. Hybrid experts-decoupled and physics-informed neural network for lithium-ion battery degradation modeling and prognosis. *Energy Storage Materials* **86**, 105002 (2026). [doi:10.1016/j.ensm.2026.105002](https://doi.org/10.1016/j.ensm.2026.105002)

<details>
<summary>BibTeX</summary>

```bibtex
@article{Zeng2026HyEDPINN,
  author  = {Zeng, Jialiu and Yang, Zhiming and Zhu, Haitao and Chen, Yifu
             and Huang, Tianlun and Tan, Penghui and Zhou, Xinyu and Zhou, Mengyuan
             and Zhang, Yun and Zhou, Huamin},
  title   = {Hybrid experts-decoupled and physics-informed neural network
             for lithium-ion battery degradation modeling and prognosis},
  journal = {Energy Storage Materials},
  volume  = {86},
  pages   = {105002},
  year    = {2026},
  doi     = {10.1016/j.ensm.2026.105002}
}
```

</details>
