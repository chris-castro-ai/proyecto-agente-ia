"""Entorno: pronóstico, pérdida, costo de rotación, shocks del adversario y acciones legales.

Estado del mundo en t: log-volatilidad h_t ∈ ℝᴺ, pesos w_t, presupuesto restante b_t.
- Pronóstico VAR: m(h) = μ + Φ (h − μ).
- Pérdida diaria: ES₉₇,₅(w, h) = K_ES · sqrt(xᵀ R x), x = w ⊙ exp(h).
- Costo: Σ_i c0 · exp(γ (h_i − μ_i)) · |w'_i − w_i|.
- Shock (i, k): u = k Δ_i Σ_ε[:, i] / Σ_ε[i, i], la dirección de menor costo de Mahalanobis que
  mueve el mercado i en kΔ_i. Gasta uᵀ Σ_ε⁻¹ u = k² Δ_i² / Σ_ε[i, i] = k² K_DELTA² del
  presupuesto.
- Acciones: mantener, ±PASO en un mercado o rotar PASO de i a j. El escudo descarta las que
  salen del mandato (PISO ≤ Σw ≤ TECHO, 0 ≤ w_i ≤ TOPE).

Notación que se repite en todo el paquete (N = 5 mercados):
  h      log-volatilidad de los N mercados, vector de largo N
  w      pesos de la cartera, vector de largo N; suma entre PISO y TECHO
  b      presupuesto que le queda al adversario (B al inicio del episodio, B̂ si es la creencia)
  M      el Modelo de este archivo: calibración, costo y shocks
  m      pronóstico de h para mañana, M.pron(h)
  i, k   un shock es la clave (i, k): mercado i, tamaño k ∈ NIVELES; None es la calma
  K      ramas del mercado: calma + N · |NIVELES| shocks = 16
  J      puntos sigma del ruido: 2N = 10
  L      pérdida acumulada del episodio (costos + ES de cada día)
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .calibracion import Calibracion


@dataclass
class Modelo:
    cal: Calibracion
    c0: float
    gamma: float = C.GAMMA
    k_delta: float = C.K_DELTA
    p_adv: float = C.P_ADV
    b_escala: float = 1.0
    niveles: tuple = C.NIVELES
    shocks: dict = field(init=False)

    def __post_init__(self):
        cal = self.cal
        self.mu, self.phi, self.s_eps, self.R = cal.mu, cal.phi, cal.s_eps, cal.R
        self.N = len(self.mu)
        self.B = cal.B * self.b_escala
        self.s_inv = np.linalg.inv(self.s_eps)
        self.L = np.linalg.cholesky(self.s_eps)
        # 2N puntos sigma ±sqrt(N)·L[:, k], que reproducen la media y la covarianza del residuo
        self.sigma_pts = [s * np.sqrt(self.N) * self.L[:, k] for k in range(self.N) for s in (1, -1)]
        self.shocks = {}
        for i in range(self.N):
            delta = self.k_delta * np.sqrt(self.s_eps[i, i])
            for k in self.niveles:
                u = k * delta * self.s_eps[:, i] / self.s_eps[i, i]
                self.shocks[(i, k)] = (u, float(u @ self.s_inv @ u))

    def pron(self, h):
        """Pronóstico de h para mañana."""
        return self.mu + self.phi @ (h - self.mu)

    def es(self, h, w):
        """ES de la cartera w con volatilidades exp(h)."""
        x = w * np.exp(h)
        return float(C.K_ES * np.sqrt(x @ self.R @ x))

    def costo(self, h, w0, w1):
        """Costo de pasar de w0 a w1; rotar sale más caro con volatilidad alta."""
        return float(np.sum(self.c0 * np.exp(self.gamma * (h - self.mu)) * np.abs(w1 - w0)))
