"""Agente basado en modelo y en utilidad: estado interno, creencia sobre el presupuesto y búsqueda.

Ciclo de un día (AIMA §2.4):
  1. percibe h_t (volatilidad realizada) y la sorpresa e_t = h_t − m(h_{t−1});
  2. actualiza su creencia B̂_t sobre el presupuesto que le queda al adversario;
  3. delibera con expectiminimax (AIMA §5.5) desde (h_t, w_{t−1}, B̂_t) y elige w_t;
  4. registra percepción, estado, decisión y justificación en la traza.

B̂ forma parte del estado de búsqueda. En cada nodo del mercado las acciones del adversario son
A_MIN(b) = {calma} ∪ {shocks (i, k) con costo κ_ik ≤ b}, y cada rama descuenta su costo,
b' = b − κ_ik. El presupuesto restante limita los shocks posibles en los niveles de más abajo.
En el mundo histórico B̂ es una estimación puntual (el estado de creencia de AIMA §4.4 reducido
a un punto). En el mundo adversarial el agente descuenta el gasto que observa.

Regla de actualización en el histórico: el gasto inferido es la forma cuadrática de la parte al
alza de la sorpresa menos su media en un día normal (media_d2_pos, estimada en desarrollo):
    B̂_{t+1} = max(0, B̂_t − max(0, e⁺ᵀ Σ_ε⁻¹ e⁺ − media_d2_pos)),   e⁺ = max(e, 0).
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .entorno import Modelo, legales


# ---------------- búsqueda recursiva (cualquier profundidad) ----------------
class Buscador:
    """Expectiminimax con nodo del mercado mixto: p · MIN sobre A_MIN(b) + (1 − p) · calma.

    Gestor = MAX de −pérdida. El residuo se integra con 2N puntos sigma solo en el primer nodo de
    azar (más abajo se usa el pronóstico sin ruido). La hoja es una extensión adversarial de un
    paso: −peor_es con los pesos que quedan y el presupuesto restante.
    Con p < 1 el valor del nodo mixto mezcla el mínimo con la rama de calma y la poda α-β sobre el
    MIN deja de ser válida. Con p = 1 se poda.
    """

    def __init__(self, M: Modelo, d: int):
        self.M, self.d, self.nodos, self.hojas = M, d, 0, 0

    def ordenadas(self, h, w, b):
        M = self.M
        return sorted(legales(w), key=lambda w2: M.costo(h, w, w2) + M.peor_es(h, w2, b))

    def gestor(self, h, w, b, d, a, bb):
        self.nodos += 1
        if d == 0:
            self.hojas += 1
            return -self.M.peor_es(h, w, b)
        v = -np.inf
        for w2 in self.ordenadas(h, w, b):
            c = self.M.costo(h, w, w2)
            v = max(v, -c + self.mercado(h, w2, b, d, a + c, bb + c))
            if v >= bb:
                return v
            a = max(a, v)
        return v

    def mercado(self, h, w2, b, d, a, bb):
        M = self.M
        self.nodos += 1
        m = M.pron(h)
        pts = M.sigma_pts if d == self.d else [np.zeros(M.N)]

        def rama(i):
            m1 = M.aplicar(m, i)
            b1 = b - M.gasto(i)
            hijos = [self.gestor(m1 + e, w2, b1, d - 1, -np.inf, np.inf) for e in pts]
            return -M.es(m1, w2) + np.mean(hijos)

        if M.p_adv < 1:
            calma = rama(None)
            peor = min([calma] + [rama(i) for i in M.factibles(b)[1:]])
            return M.p_adv * peor + (1 - M.p_adv) * calma
        v = np.inf
        for i in M.factibles(b):
            v = min(v, rama(i))
            if v <= a:
                return v
            bb = min(bb, v)
        return v

    def decidir(self, h, w, b):
        mejor, mw, valores = -np.inf, w, []
        for w2 in self.ordenadas(h, w, b):
            c = self.M.costo(h, w, w2)
            v = -c + self.mercado(h, w2, b, self.d, mejor + c, np.inf)
            valores.append((float(v), w2))
            if v > mejor:
                mejor, mw = v, w2
        return mw, float(mejor), valores


# ---------------- profundidad 2 vectorizada ----------------
def _es(M, H, W, K):
    X = W * np.exp(H)
    return K * np.sqrt(np.einsum("...i,ij,...j->...", X, M.R, X))


def _pron(M, H):
    return M.mu + (H - M.mu) @ M.phi.T


def _mixto(M, ramas, factible):
    """ramas (..., K) con la rama 0 = calma; factible (..., K) booleano."""
    peor = np.where(factible, ramas, np.inf).min(axis=-1)
    peor = np.where(np.isfinite(peor), peor, 0.0)       # filas sin rama factible se descartan más arriba
    return M.p_adv * peor + (1 - M.p_adv) * ramas[..., 0]


def valores_d2(M: Modelo, h, w, b):
    """Valor exacto de cada acción de la raíz a profundidad 2 (mismo árbol que Buscador(M, 2)).

    Raíz gestor → mercado mixto con puntos sigma → gestor → mercado mixto sin ruido → hoja.
    Las K·J posiciones hijas de cada acción se evalúan como un tensor, con máscaras de presupuesto.
    Los ejes de los arreglos: K ramas del mercado hoy, J puntos sigma, K' y K'' ramas de mañana y
    pasado mañana, A' acciones del gestor mañana, N mercados.
    """
    from . import config as C
    claves = [None] + list(M.shocks)
    U = np.array([np.zeros(M.N)] + [M.shocks[k][0] for k in claves[1:]])   # (K, N) salto de h por rama
    cb = np.array([0.0] + [M.shocks[k][1] for k in claves[1:]])          # (K,) gasto de cada rama
    E = np.array(M.sigma_pts)                                              # (J, N) ruido
    K_ES, p = C.K_ES, M.p_adv

    acc = legales(w)                     # acciones de la raíz
    vals = []
    m = _pron(M, h)
    fact0 = cb <= b + 1e-9               # ramas que el presupuesto permite hoy
    for wa in acc:
        # día 1: el gestor fija wa y el mercado responde con cada rama
        c = M.costo(h, w, wa)
        m1 = m + U                                               # (K, N)
        es_hoy = _es(M, m1, wa, K_ES)                            # (K,)
        b1 = b - cb                                              # presupuesto tras cada rama

        # día 2: desde cada h posible (rama × punto sigma) el gestor elige entre las acciones Wp
        H1 = m1[:, None, :] + E[None, :, :]                      # (K, J, N)
        Wp = np.array(legales(wa))                               # (A', N)
        amp = M.c0 * np.exp(M.gamma * (H1 - M.mu))               # costo por unidad rotada
        costo_h = np.einsum("kjn,an->kja", amp, np.abs(Wp - wa))  # (K, J, A')
        m2k = _pron(M, H1)[:, :, None, :] + U[None, None]        # (K, J, K', N)
        es1 = _es(M, m2k[:, :, :, None, :], Wp[None, None, None], K_ES)   # (K, J, K', A')
        b2 = b1[:, None] - cb[None, :]
        fact1 = cb[None, :] <= b1[:, None] + 1e-9

        # hoja: ES de pasado mañana bajo el peor shock que aún cabe en el presupuesto
        m3k = _pron(M, m2k)[:, :, :, None, :] + U                # (K, J, K', K'', N)
        es_hoja = _es(M, m3k[..., None, :], Wp, K_ES)            # (K, J, K', K'', A')
        fact2 = cb[None, None, :] <= b2[:, :, None] + 1e-9
        peor = np.where(fact2[:, None, :, :, None], es_hoja, -np.inf).max(axis=3)

        # ramas con presupuesto negativo (shock infactible en el nivel 1) no tienen hoja factible; se
        # descartan más arriba con fact1, pero se deja un valor finito para que p = 0 no dé 0·(−∞)
        peor = np.where(np.isfinite(peor), peor, 0.0)
        hoja = -(p * peor + (1 - p) * es_hoja[:, :, :, 0, :])

        # se sube por el árbol: nodo mixto de mañana, mejor acción, promedio del ruido, nodo de hoy
        ramas1 = -es1 + hoja
        f1 = np.broadcast_to(fact1[:, None, :, None], ramas1.shape)
        mk1 = _mixto(M, np.moveaxis(ramas1, 2, -1), np.moveaxis(f1, 2, -1))   # (K, J, A')
        hijo = (-costo_h + mk1).max(axis=-1)
        ramas0 = -es_hoy + hijo.mean(axis=1)
        vals.append(-c + _mixto(M, ramas0, fact0))
    return acc, np.array(vals)


def decidir_d2(M, h, w, b):
    acc, v = valores_d2(M, h, w, b)
    i = int(np.argmax(v))
    return acc[i], float(v[i]), [(float(x), a) for x, a in zip(v, acc)]


# ---------------- agente ----------------
@dataclass
class EstadoAgente:
    """Estado interno del agente, que se puede inspeccionar en cualquier paso."""
    t: int
    h: np.ndarray            # log-volatilidad percibida hoy
    w: np.ndarray            # pesos vigentes
    b_hat: float             # creencia puntual sobre el presupuesto restante del adversario
    sorpresa: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gasto_percibido: float = 0.0
    alfa: float = 3.0        # creencia Beta(alfa, beta) sobre la probabilidad de ataque (variante adaptativa)
    beta: float = 7.0

    @property
    def p_hat(self):
        return self.alfa / (self.alfa + self.beta)


class Agente:
    """Con adaptativo = False el agente planifica siempre con M.p_adv (0,3).

    Con adaptativo = True planifica con la media p̂ de su creencia Beta, que actualiza cada día
    según haya visto o no un ataque. Cuenta como ataque un gasto observado mayor que cero o, si el
    gasto no se observa, una sorpresa que gasta al menos UMBRAL_ATAQUE (lo que cuesta un shock
    mediano). La configuración principal usa adaptativo = False y umbral_rotar = 0. Las dos
    variantes se probaron en validación.
    """
    UMBRAL_ATAQUE = 4.0

    def __init__(self, M: Modelo, profundidad: int = 2, media_d2_pos: float = 0.0,
                 adaptativo: bool = False, umbral_rotar: float = 0.0):
        self.M, self.d, self.media_d2_pos, self.adaptativo = M, profundidad, media_d2_pos, adaptativo
        self.umbral_rotar = umbral_rotar   # rota solo si gana al menos umbral_rotar·|valor de mantener|

    def modelo_de_planificacion(self, s: EstadoAgente):
        if not self.adaptativo:
            return self.M
        import dataclasses
        return dataclasses.replace(self.M, p_adv=s.p_hat)

    def deliberar(self, s: EstadoAgente):
        t0 = time.perf_counter()
        M = self.modelo_de_planificacion(s)
        if self.d == 2:
            w2, v, valores = decidir_d2(M, s.h, s.w, s.b_hat)
            nodos = None
        else:
            B = Buscador(M, self.d)
            w2, v, valores = B.decidir(s.h, s.w, s.b_hat)
            nodos = B.nodos

        if self.umbral_rotar > 0:
            v_mant = next(x for x, a in valores if np.allclose(a, s.w))
            if v - v_mant < self.umbral_rotar * abs(v_mant):
                w2, v = s.w.copy(), v_mant

        top = sorted(valores, key=lambda x: -x[0])[:3]
        mejores = [{"w": a.round(2).tolist(), "valor": x} for x, a in top]
        return w2, {"p_hat": M.p_adv, "valor_raiz": v, "mejores_3": mejores,
                    "n_acciones": len(valores), "nodos": nodos, "segundos": time.perf_counter() - t0}

    def gasto_desde_sorpresa(self, e):
        ep = np.maximum(e, 0.0)
        return max(0.0, float(ep @ self.M.s_inv @ ep) - self.media_d2_pos)

    def percibir(self, s: EstadoAgente, h_nuevo, w_decidido, gasto_observado=None):
        """Nuevo estado tras observar h_{t+1}. Con gasto_observado (mundo adversarial) B̂ lo descuenta
        tal cual; sin él (histórico) se infiere de la sorpresa al alza."""
        e = h_nuevo - self.M.pron(s.h)
        g = self.gasto_desde_sorpresa(e) if gasto_observado is None else gasto_observado
        ataque = g > 0 if gasto_observado is not None else g >= self.UMBRAL_ATAQUE
        return EstadoAgente(t=s.t + 1, h=h_nuevo, w=w_decidido, b_hat=max(0.0, s.b_hat - g),
                            sorpresa=e, gasto_percibido=g,
                            alfa=s.alfa + ataque, beta=s.beta + (not ataque))
