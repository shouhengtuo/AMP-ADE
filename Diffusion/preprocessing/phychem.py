

from typing import Dict

import numpy as np

HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

CHARGE = {
    'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0,
}

_AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def compute_phychem_features(seq: str) -> Dict[str, float]:
    
    length = len(seq)
    seq = seq.upper()
    counts = {aa: seq.count(aa) for aa in _AA_ALPHABET}

    net_charge = sum(CHARGE.get(aa, 0.0) * counts.get(aa, 0) for aa in counts)
    charge_density = net_charge / length if length > 0 else 0.0

    hydro_vals = [HYDROPATHY.get(aa, 0.0) for aa in seq]
    gravy = float(np.mean(hydro_vals))

    rad = np.radians(100.0)
    sum_sin = sum(np.sin(i * rad) * HYDROPATHY.get(aa, 0.0)
                  for i, aa in enumerate(seq))
    sum_cos = sum(np.cos(i * rad) * HYDROPATHY.get(aa, 0.0)
                  for i, aa in enumerate(seq))
    hydro_moment = float(np.sqrt(sum_sin**2 + sum_cos**2) / length) if length > 0 else 0.0

    aromatic = float((counts.get('F', 0) + counts.get('Y', 0) + counts.get('W', 0)) / length)
    proline = float(counts.get('P', 0) / length)
    glycine = float(counts.get('G', 0) / length)

    return {
        "length": length,
        "net_charge": net_charge,
        "charge_density": charge_density,
        "gravy": gravy,
        "hydro_moment": hydro_moment,
        "aromatic": aromatic,
        "proline": proline,
        "glycine": glycine,
    }
