<h1 align="center">EuLearn: a 3D database for learning Euler characteristics</h1>
<br>

<p align="center">
<img width="600" alt="EuLearn Sample Image" src="DatabaseGenerator/EuLearn.png"/>
</p>
<p align="center">
  <em>Figure 1. Representative EuLearn surfaces spanning topological genera 0 through 10.</em>
</p>
<br>

[![Paper](https://img.shields.io/badge/Paper-MLST-blue)](http://iopscience.iop.org/article/10.1088/2632-2153/ae622e)
[![Dataset](https://img.shields.io/badge/Dataset-HuggingFace-green)](https://huggingface.co/datasets/appliedgeometry/EuLearn)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/appliedgeometry/EuLearn_db/blob/main/Singular_Knots_Self_Intersections.ipynb)
[![License](https://img.shields.io/github/license/appliedgeometry/EuLearn_db)](https://github.com/appliedgeometry/EuLearn_db/blob/main/LICENSE)
[![Contributors](https://img.shields.io/github/contributors/appliedgeometry/EuLearn_db)](https://github.com/appliedgeometry/EuLearn_db/graphs/contributors)
<br>

This repo hosts the code to generate [EuLearn](http://iopscience.iop.org/article/10.1088/2632-2153/ae622e) surfaces and the geometric deep learning architectures that were trained and evaluated on the [EuLearn Dataset](https://huggingface.co/datasets/appliedgeometry/EuLearn).

The folder structure is as follows:

[**DatabaseGenerator:**](DatabaseGenerator) contains the code used to generate EuLearn surfaces from scalar fields via the Marching Cubes algorithm.

[**Architectures:**](Architectures) hosts the geometric deep learning models that perform implicit topological data analysis by learning topological invariants from geometric data.

[**Sampling:**](Sampling) contains the 3k-vertex point clouds sampled from the benchmark EuLearn dataset, which were used to train the benchmark architectures.
<br><br>


### Lissajous Knot Deformation

The surfaces are constructed via tubular neighborhoods around singular Lissajous knots. Sweeping the phase parameter deforms the knot continuously. This produces additional double–points at symmetric values of the phase, which ultimately yields distinct topological surfaces.

<p align="center">
  <img width="1200" alt="Lissajous singular knot (4,5,7) phase sweeping animation" src="DatabaseGenerator/457phase.gif"/>
  Figure 2. Continuous deformation of the Lissajous singular knot (4,5,7) induced by a sweep of the z--phase.
</p><br>


### Surface Construction

<!-- <p align="center">
<img width="500" alt="Animation of an EuLearn Surface for (4,5,7, 0,0,π/2)" src="DatabaseGenerator/457_00pi2.gif"/>
</p>
<p align="center">
  <em>Figure 3. EuLearn surface generated from the Lissajous singular knot (4,5,7) with phase parameter φ<sub>z</sub> = π/2.</em>
</p>
<br><br>

<div align="center">
<img width="500" alt="Animation of an EuLearn Surface for (2,3,5, π/2,0,0)" src="DatabaseGenerator/235_pi200.gif"/>

Figure 4. EuLearn surface generated from the Lissajous singular knot (2,3,5) with phase parameter $\phi_x = \pi/2$.
</div><br> -->

![Animation of an EuLearn Surface for (4,5,7, 0,0,π/2)](DatabaseGenerator/457_00pi2.gif)
<p>Figure 3. EuLearn surfaces generated from the Lissajous singular knots (4,5,7) with φ<sub>z</sub> = π/2.</p><br><br>

![Animation of an EuLearn Surface for (2,3,5, π/2,0,0)](DatabaseGenerator/235_pi200.gif)
<p>Figure 4. EuLearn surface generated from the Lissajous singular knot (2,3,5) with φ<sub>x</sub> = π/2 and a sinusoidal variation of frequency 6 for the tubular neighborhood radius profile.</p><br>


## Citation

If you use EuLearn in your research, please cite:

```
Pablo Suárez-Serrato, Rodrigo Fritz, Víctor Mijangos, Anayanzi Martínez, Eduardo Velázquez Richards.
«EuLearn: a 3D database for learning Euler characteristics»
Machine Learning: Science and Technology, Vol. 7, No. 3, 030601 (2026).
http://iopscience.iop.org/article/10.1088/2632-2153/ae622e
```

You can also copy-paste the BibTex citation:

```bibtex
@article{Suárez-Serrato_2026,
  author = {Suárez-Serrato, Pablo and Fritz, Rodrigo and Mijangos, Victor and Martínez, Anayanzi and Velazquez Richards, Eduardo},
  title = {EuLearn: a 3D database for learning Euler characteristics},
  journal = {Machine Learning: Science and Technology},
  publisher = {IOP Publishing},
  url = {https://doi.org/10.1088/2632-2153/ae622e},
  doi = {10.1088/2632-2153/ae622e},
  year = {2026},
  month = {5},
  volume = {7},
  number = {3},
  eid = {030601}
}
```
