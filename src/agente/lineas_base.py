"""Líneas base sin árbol de búsqueda.

- estática t0: elige en t0 el portafolio de menor costo + ES pronosticado y lo mantiene los T días.
- predictiva: cada día, menor costo + ES de mañana con el pronóstico VAR (sin adversario).
- robusta(H): cada día, menor costo/H + ES del nodo mixto de mañana. H = 1 es la regla robusta de
  un paso. Con H = 2 y 3 el costo de rotar se reparte en H días de tenencia (robustas
  amortizadas). Con φ = 0 y un presupuesto que alcanza para dos shocks de 2Δ, d1 decide igual que
  robusta(2).
- recocido: plan de T días fijado en t0 (lazo abierto) y optimizado con recocido simulado.
  Con el objetivo "modelo" minimiza la pérdida media en S escenarios del modelo de planificación
  (es la línea base). Con el objetivo "semilla" optimiza sobre el mismo episodio que se evalúa y
  sirve solo como cota de referencia.
"""
import numpy as np

from . import config as C
from .entorno import Modelo, grilla_mandato, legales, en_mandato
from .mundo import simular_secuencia


def estatica_t0(M: Modelo, h0, w0):
    m = M.pron(h0)
    return min(grilla_mandato(), key=lambda x: M.costo(h0, w0, x) + M.es(m, x)).astype(float)


def predictiva(M: Modelo, h, w):
    m = M.pron(h)
    return min(legales(w), key=lambda w2: M.costo(h, w, w2) + M.es(m, w2))


def robusta(M: Modelo, h, w, b, H=1):
    return min(legales(w), key=lambda w2: M.costo(h, w, w2) / H + M.peor_es(h, w2, b))


# ---------------- recocido simulado en lazo abierto ----------------
def movimientos(n=C.N):
    """Catálogo de movimientos: mantener, ±PASO en un mercado, rotar PASO de i a j."""
    out = [np.zeros(n)]
    for i in range(n):
        for s in (1, -1):
            v = np.zeros(n)
            v[i] = s * C.PASO
            out.append(v)
    for i in range(n):
        for j in range(n):
            if i != j:
                v = np.zeros(n)
                v[i] -= C.PASO
                v[j] += C.PASO
                out.append(v)
    return np.array(out)


MOV = movimientos()


def pesos_de_plan(w0, plan):
    """Aplica el plan (índices de movimientos) con el escudo: un movimiento ilegal se vuelve mantener."""
    W, w = [], np.asarray(w0, float)
    for k in plan:
        v = w + MOV[k]
        if en_mandato(v):
            w = v
        W.append(w.copy())
    return np.array(W)
