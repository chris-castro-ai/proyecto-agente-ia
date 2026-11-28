"""Costo computacional de una decisión: conteo de nodos y tiempos medidos.

Sin poda (nodo mixto con p < 1), con A acciones del gestor, K = 1 + N·|NIVELES| respuestas del
mercado y J = 2N puntos sigma solo en el primer nodo de azar:
    d1: nodos = A (1 + K J); hojas = A K J
    d2: hojas = A K J A' K'
Cada hoja evalúa el ES bajo los K'' shocks del día siguiente.
Uso: uv run python -m agente.costo   (escribe experimentos/costo.json)

AIMA §5.5 (pp. 164-168): costo de expectiminimax en nodos y tiempo.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from .agente import Buscador, valores_d2
from .calibracion import calibrar
from .datos import cargar
from .entorno import Modelo, grilla_mandato, legales


def conteo(A, K, J, A2=None):
    A2 = A if A2 is None else A2
    return {"hojas_d1": A * K * J, "evals_es_d1": A * K * (1 + J * K),
            "hojas_d2": A * K * J * A2 * K, "evals_es_d2": A * K * (1 + J * (A2 * K * (1 + K)))}


def medir(n_estados=30, semilla=0):
    cal = calibrar(*cargar())
    M = Modelo(cal, c0=0.004)
    K, J = 1 + len(M.shocks), len(M.sigma_pts)
    G = grilla_mandato()
    n_acc = [len(legales(w.astype(float))) for w in G]

    rng = np.random.default_rng(semilla)
    t1, t2, nod = [], [], []
    for _ in range(n_estados):
        w = G[rng.integers(len(G))].astype(float)
        h = cal.mu + 2 * np.linalg.cholesky(cal.s_eps) @ rng.standard_normal(C.N)
        B = Buscador(M, 1)
        s = time.perf_counter()
        B.decidir(h, w, M.B)
        t1.append(time.perf_counter() - s)
        nod.append(B.nodos)
        s = time.perf_counter()
        valores_d2(M, h, w, M.B)
        t2.append(time.perf_counter() - s)

    # la versión recursiva de d2 se mide en un solo estado, con pocas acciones legales
    esquina = np.array([0.4, 0.3, 0.0, 0.0, 0.0])
    B = Buscador(M, 2)
    s = time.perf_counter()
    B.decidir(cal.mu, esquina, M.B)

    out = {"K": K, "J": J,
           "acciones": {"min": min(n_acc), "mediana": float(np.median(n_acc)), "max": max(n_acc)},
           "formula_peor_caso": conteo(max(n_acc), K, J),
           "formula_mediana": conteo(int(np.median(n_acc)), K, J),
           "d1_recursivo_s": {"mediana": float(np.median(t1)), "max": float(max(t1))},
           "d1_nodos_mediana": float(np.median(nod)),
           "d2_vectorizado_s": {"mediana": float(np.median(t2)), "max": float(max(t2))},
           "d2_recursivo_esquina": {"acciones": len(legales(esquina)), "nodos": B.nodos,
                                    "s": time.perf_counter() - s}}
    return out


if __name__ == "__main__":
    r = medir()
    ruta = Path(__file__).resolve().parents[2] / "experimentos" / "costo.json"
    json.dump(r, open(ruta, "w"), indent=1)
    print(json.dumps(r, indent=1))
