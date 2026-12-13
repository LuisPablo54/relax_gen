"""RelaxGEN: bio-inspired optimization algorithms with a simple API."""

import logging

from .algorithms.differential_evolution import DifferentialEvolution
from .algorithms.eda import EDA
from .algorithms.genetic import GeneticAlgorithm
from .algorithms.quantum import QuantumGeneticAlgorithm
from .algorithms.symbolic_regression import SymbolicRegressor
from .api import maximize, minimize
from .core.base import BaseOptimizer
from .core.result import OptimizeResult
from .utils.curve_fitting import curve_fit_objective

__version__ = "1.1.0"
__all__ = [
    "__version__", "OptimizeResult", "BaseOptimizer",
    "GeneticAlgorithm", "QuantumGeneticAlgorithm", "DifferentialEvolution", "EDA", "SymbolicRegressor",
    "minimize", "maximize", "curve_fit_objective",
]

logging.getLogger("relaxgen").addHandler(logging.NullHandler())
