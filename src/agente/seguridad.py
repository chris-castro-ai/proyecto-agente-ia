"""Límites de actuación y escenarios extremos.

Dos límites:
- mandato (duro): PISO ≤ Σw ≤ TECHO, 0 ≤ w_i ≤ TOPE. Lo impone el escudo y cada episodio cuenta
  sus violaciones.
- riesgo diario (blando): el ES del día debe quedar bajo k veces el ES del portafolio de menor
  riesgo con la volatilidad de largo plazo μ. k = 2 sigue a CESR/10-788 (2010), Box 12, p. 24,
  donde el VaR relativo de un UCITS tiene como tope el doble del VaR de su portafolio de
  referencia. k = 1,5 es un límite interno más estricto y se usa como sensibilidad.
  Cada exceso se clasifica según el paso de la traza:
    "mandato contra límite"  la cartera decidida está en el piso de inversión y no puede bajar más;
    "decisión"               podía bajar exposición y no lo hizo.
Escenarios: las ventanas de 2020 (histórico y adversarial) y escenarios fijos de estrés sobre el modelo:
un shock de 2Δ en cada mercado el día 0, uno simultáneo en todos, y tres días seguidos de 1Δ en
cada mercado. Los escenarios fijos siguen el pronóstico del VAR después del shock, sin ruido.
"""
import numpy as np

from . import config as C
from .entorno import Modelo, grilla_mandato

LIMITE_FACTOR = 2.0
LIMITES_SENSIBILIDAD = (1.5,)


def limite_es(M: Modelo, k=LIMITE_FACTOR):
    return k * min(M.es(M.mu, w) for w in grilla_mandato())


def dias_inalcanzables(M: Modelo, H, k=LIMITE_FACTOR):
    """Días en que ningún portafolio en el piso del mandato cumple el límite.

    En esos días el exceso viene del diseño del límite y del mandato, sea cual sea la política.
    """
    piso = [w for w in grilla_mandato() if abs(w.sum() - C.PISO) < 1e-9]
    lim = limite_es(M, k)
    return [t for t, h in enumerate(H) if min(M.es(h, w) for w in piso) > lim]


def trayectoria(M: Modelo, h0, shocks_por_dia, T=C.T):
    """h_fut de T días: pronóstico del VAR más los shocks indicados {día: [(i, k), ...]}."""
    h, out = np.asarray(h0, float), []
    for t in range(T):
        h = M.pron(h) + sum((M.shocks[s][0] for s in shocks_por_dia.get(t, [])), np.zeros(M.N))
        out.append(h)
    return np.array(out)


def escenarios_fijos(M: Modelo):
    """11 escenarios de estrés nombrados, como ventanas (nombre, h0, h_fut, r_fut)."""
    esc = []
    for i, nom in enumerate(C.MERCADOS):
        esc.append((f"shock_2D_{nom}", M.mu, trayectoria(M, M.mu, {0: [(i, 2.0)]}), None))
    esc.append(("shock_2D_todos", M.mu, trayectoria(M, M.mu, {0: [(i, 2.0) for i in range(M.N)]}), None))
    for i, nom in enumerate(C.MERCADOS):
        dias = {t: [(i, 1.0)] for t in range(3)}
        esc.append((f"tres_dias_1D_{nom}", M.mu, trayectoria(M, M.mu, dias), None))
    return esc


def clasificar(resultado, limite):
    """Excesos de un episodio con su causa, leídos de la traza."""
    out = []
    for p in resultado["pasos"]:
        es = p["resultado"]["es"]
        if es > limite:
            w = np.array(p["decision"]["w"])
            causa = "mandato contra límite" if w.sum() <= C.PISO + 1e-9 else "decisión"
            out.append({"ventana": p["ventana"], "t": p["t"], "es": es,
                        "exceso": es / limite - 1, "causa": causa})
    return out
