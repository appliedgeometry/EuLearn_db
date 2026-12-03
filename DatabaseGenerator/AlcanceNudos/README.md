# Reach Estimator

This code is used by EuLearn's **automatic** method, which estimates the reach of the manifold.

The main script is `Inicio.py`, which estimates the reach and generates curve and mesh representations for a given number of frequency triplets in `AlcanceInicial/Ternas/Ternas.txt`, that define each Lissajous parameterized curve.

It outputs two PLY files consisting on a 1D representation of the parameterized curve and a 2D triangulated mesh of the surface that corresponds to the thickened curve, both embedded in 3D.
If the curve has self-intersections or the estimated reach exceeds the threshold, the mesh PLY file is not generated.

`Inicio.py` receives as input: 
- The indices from the list of frequency triplets $(n_x, n_y, n_z)$ in `AlcanceInicial/Ternas/Ternas.txt`.
- Number of nodes for the curve.
- Number of thickening iterations.
- The phase shifts for each coordinate of the parameterization.
- The threshold value for the reach estimation.

The list of frequency triplets $(n_x, n_y, n_z)$ in `AlcanceInicial/Ternas/Ternas.txt` is created by the script `AlcanceInicial/Ternas/GeneraTernas.py`, which must be relatively prime integers in order to avoid self-intersections of the curve.
