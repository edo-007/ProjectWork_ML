"""
discretization
==============
Pacchetto per la discretizzazione di feature continue, sia per problemi di
classificazione (EntropyMDL, EqualFreq) che di regressione (quantile_binning).
"""

from .discretizer import EqualFreq, EntropyMDL
from .discretizer_numba import EqualFreq as EqualFreqNumba, EntropyMDL as EntropyMDLNumba
from .discretizer_regression import quantile_binning
from .reconstruction import (
    get_interval_distributions,
    build_compact_dataset,
    reconstruct_from_column,
)

__all__ = [
    "EqualFreq",
    "EntropyMDL",
    "EqualFreqNumba",
    "EntropyMDLNumba",
    "quantile_binning",
    "get_interval_distributions",
    "build_compact_dataset",
    "reconstruct_from_column",
]
