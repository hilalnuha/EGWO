# EGWO

Enhanced GWO (EGWO) for power transmission optimization

## Files

- `swarm_power_opt.ipynb` — full notebook: transmission power optimization for a fully connected WSN cluster, comparing EGWO with PSO, CSO, BESO, GA, GWO, SA, SSA, TSO, and WOA.
- `egwo.py` — minimal standalone EGWO for minimization and maximization (NumPy only).

## Minimal usage

```python
import numpy as np
from egwo import egwo

# Minimization
x, f, curve = egwo(lambda x: np.sum(x**2), -10, [10] * 5, mode="min")

# Maximization
x, f, curve = egwo(lambda x: 5 - np.sum((x - 2) ** 2), -10, [10] * 5, mode="max")
```

EGWO differs from the standard GWO in the control parameter, which decreases non-linearly:
`a = 2 * cos(pi * t / (2 * T))` instead of `a = 2 - 2 * t / T`.

## Citation

If you use this code, please cite:

M. N. Fauzan, R. Munadi, S. Sumaryo, and H. H. Nuha, "Enhanced Grey Wolf Optimization for Efficient Transmission Power Optimization in Wireless Sensor Network," *Applied System Innovation*, vol. 8, no. 2, p. 36, 2025. https://doi.org/10.3390/asi8020036

```bibtex
@article{fauzan2025egwo,
  author  = {Fauzan, Mohamad Nurkamal and Munadi, Rendy and Sumaryo, Sony and Nuha, Hilal Hudan},
  title   = {Enhanced Grey Wolf Optimization for Efficient Transmission Power Optimization in Wireless Sensor Network},
  journal = {Applied System Innovation},
  volume  = {8},
  number  = {2},
  pages   = {36},
  year    = {2025},
  doi     = {10.3390/asi8020036}
}
```
