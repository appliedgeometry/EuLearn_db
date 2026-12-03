# Reach Estimator

This code is used by EuLearn's **automatic** method, which estimates the reach of the manifold.

The main script is `Inicio.py`. It outputs two PLY files consisting on the parameterized curve and the triangulated mesh of the resulting knot surface.

If the curve has self-intersections or the estimated reach exceeds the threshold, the mesh PLY file is not generated.

Input: 
- Number of curves.
- Number of parameters for the parameterized curve (up to six: three frequencies and up to three phase shifts).
- Frequency triplet $(n_x, n_y, n_z)$.
- Number of thickening iterations.
- Number of nodes for the curve.

The list of frequency triplets is taken from `AlcanceInicial/Ternas/Ternas.txt`, which is created by the script `AlcanceInicial/Ternas/GeneraTernas.py` in which the integer values for the frequencies $(n_x, n_y, n_z)$ are set, which must be relatively prime in order to avoid self-intersections of the curve.
