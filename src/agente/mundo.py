"""Mundo adversarial: sorteos comunes y simulación vectorizada de secuencias de pesos.

Los sorteos de un episodio salen de una sola semilla: Z (T × N) para el residuo y U (T) para la
Bernoulli diaria del ataque. Se sortean todos los días, haya ataque o no, y todas las políticas
enfrentan el mismo azar (números aleatorios comunes).
La simulación vectorizada usa el adversario voraz. Si ataca, elige el shock factible que más sube
el ES de mañana para los pesos que el gestor acaba de fijar.

AIMA §2.3: entorno multiagente, estocástico y secuencial; aquí se sortea su azar.
"""
import numpy as np

from . import config as C


def sorteos(semilla, T=C.T, N=C.N):
    rng = np.random.default_rng(semilla)
    return rng.standard_normal((T, N)), rng.uniform(size=T)


def tablas_shock(M):
    claves = [None] + list(M.shocks)
    U = np.array([np.zeros(M.N)] + [M.shocks[k][0] for k in claves[1:]])
    cb = np.array([0.0] + [M.shocks[k][1] for k in claves[1:]])
    return claves, U, cb


def es_vec(M, H, W):
    X = W * np.exp(H)
    return C.K_ES * np.sqrt(np.einsum("...i,ij,...j->...", X, M.R, X))


def simular_secuencia(M, h0, w0, b0, W, Z, Ub, p_eval):
    """Pérdida de una secuencia fija de pesos W (T × N) en S escenarios a la vez.

    Z: (S, T, N) residuos estándar; Ub: (S, T) uniformes del ataque. Devuelve L por escenario (S,).
    Evalúa un plan en lazo abierto: los pesos de cada día vienen fijados de antemano en W.
    """
    S, T = Ub.shape
    _, U, cb = tablas_shock(M)           # U (K, N) salto de h por rama, cb (K,) gasto de cada rama
    h = np.broadcast_to(h0, (S, M.N)).copy()
    b = np.full(S, float(b0))
    w_prev = np.asarray(w0, float)
    L = np.zeros(S)

    for t in range(T):
        w = W[t]
        amp = M.c0 * np.exp(M.gamma * (h - M.mu))           # costo por unidad rotada
        L += amp @ np.abs(w - w_prev)

        m = M.mu + (h - M.mu) @ M.phi.T                       # (S, N)
        cand = m[:, None, :] + U[None]                         # (S, K, N)
        es_c = es_vec(M, cand, w)                              # (S, K)
        es_c = np.where(cb[None] <= b[:, None] + 1e-9, es_c, -np.inf)   # sin presupuesto, rama fuera

        # el adversario voraz elige la rama de mayor ES; si no ataca, rama 0 (calma)
        k = es_c.argmax(axis=1)
        ataca = Ub[:, t] < p_eval
        k = np.where(ataca, k, 0)

        h = m + U[k] + Z[:, t] @ M.L.T
        b = np.maximum(0.0, b - cb[k])
        L += es_vec(M, h, w)
        w_prev = w
    return L
