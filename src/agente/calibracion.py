"""Calibración con el período de desarrollo (2007-11-20 a 2013-12-31).

La log-volatilidad sigue un VAR(1):
    h_t = c + Φ h_{t−1} + ε_t,   ε_t ~ (0, Σ_ε),   μ = (I − Φ)⁻¹ c.
El presupuesto del adversario B se mide con la suma de distancias de Mahalanobis ε'Σ_ε⁻¹ε en
ventanas de T días: B es el percentil 95 de esa suma menos su media. B mide cuánta más sorpresa
trae una ventana de estrés que una ventana típica.
R es la matriz de correlación de los retornos diarios y se usa en el ES del portafolio.

AIMA §2.4 (pp. 47-60): el modelo de transición del agente basado en modelo sale de aquí.
"""
import json
from dataclasses import dataclass, asdict

import numpy as np

from . import config as C


@dataclass
class Calibracion:
    mu: np.ndarray
    phi: np.ndarray
    s_eps: np.ndarray
    R: np.ndarray
    B: float
    media_d2: float
    media_d2_pos: float
    radio_espectral: float
    mercados: list

    def guardar(self, ruta):
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}
        with open(ruta, "w") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def leer(cls, ruta):
        d = json.load(open(ruta))
        for k in ("mu", "phi", "s_eps", "R"):
            d[k] = np.array(d[k])
        return cls(**d)


def calibrar(h, r, fin=C.FIN_DEV, T=C.T):
    """Estima el VAR(1) por mínimos cuadrados ecuación por ecuación y deriva B y R."""
    dev = h[h.index < fin].to_numpy()
    X = np.column_stack([np.ones(len(dev) - 1), dev[:-1]])
    coef, *_ = np.linalg.lstsq(X, dev[1:], rcond=None)
    c, phi = coef[0], coef[1:].T
    n = len(c)
    mu = np.linalg.solve(np.eye(n) - phi, c)

    eps = dev[1:] - X @ coef
    s_eps = np.cov(eps.T)
    s_inv = np.linalg.inv(s_eps)
    d2 = np.einsum("ti,ij,tj->t", eps, s_inv, eps)
    sumas = np.convolve(d2, np.ones(T), "valid")

    # solo sorpresas al alza; su media (media_d2_pos) sirve para estimar B̂ en el mundo histórico
    ep = np.maximum(eps, 0.0)
    d2p = np.einsum("ti,ij,tj->t", ep, s_inv, ep)

    rdev = r[r.index < fin].to_numpy()
    return Calibracion(mu=mu, phi=phi, s_eps=s_eps, R=np.corrcoef(rdev.T),
                       B=float(np.percentile(sumas, 95) - sumas.mean()),
                       media_d2=float(d2.mean()), media_d2_pos=float(d2p.mean()),
                       radio_espectral=float(max(abs(np.linalg.eigvals(phi)))),
                       mercados=list(h.columns))
