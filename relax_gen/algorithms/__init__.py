# __init__.py dentro de algoritmos/
from .binary import alg_binary
from .quantum import alg_quantum
from .eda import alg_eda
from .genetic_prog import alg_gp
from .diff_evolution import alg_diff_evolution 

__all__ = ["alg_binary", "alg_quantum", "alg_eda", "alg_gp", "alg_diff_evolution"]