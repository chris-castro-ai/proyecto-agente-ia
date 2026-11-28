"""Episodios de evaluación en los dos mundos.

El adversario de evaluación está separado del que el agente usa para planificar.

El agente siempre planifica con M_plan (p = 0,3 y el B calibrado). El mundo usa M_eval, que puede
tener otro presupuesto (B_eval) y atacar con otra probabilidad (p_eval). Tipos de adversario:
  voraz    ataca con prob. p_eval y elige el shock factible que más sube el ES de mañana;
  guarda   guarda el presupuesto los primeros T − 3 días y después actúa como el voraz.
Observación del presupuesto en el adversarial:
  exacta   el agente descuenta el costo del shock realizado;
  ruidosa  el agente no ve el shock y lo infiere de la sorpresa, como en el histórico.
En el histórico la volatilidad es la realizada y no hay adversario.

AIMA §2.1 (pp. 36-39, Fig. 2.1): el ciclo agente-entorno. §2.3: la medida de desempeño.
"""
import dataclasses
import json
import time

import numpy as np

from . import config as C
from .agente import Agente, EstadoAgente
from .entorno import Modelo, grilla_mandato, en_mandato
from .lineas_base import (Recocido, escenarios_modelo, estatica_t0, pesos_de_plan, predictiva,
                          robusta)
from .mundo import sorteos
from . import trazas as TZ

POLITICAS = ["estatica", "predictiva", "robusta1", "robusta_am2", "robusta_am3", "d1", "d2",
             "recocido_modelo", "recocido_semilla"]
S_RECOCIDO = 32


def iteraciones_recocido(M, evals_d2_por_decision=14.1e6, T=C.T, S=S_RECOCIDO):
    """Iteraciones que igualan las evaluaciones de ES del recocido con las de d2 en una ventana."""
    K = 1 + len(M.shocks)
    return int(round(evals_d2_por_decision * T / (S * T * (K + 1))))


def arranque(M, h0):
    m = M.pron(h0)
    return min(grilla_mandato(), key=lambda x: M.es(m, x)).astype(float)


def _perdida_historica(M, h0, w0, W, h_fut):
    h, wp, L = h0, w0, 0.0
    for t in range(len(W)):
        L += M.costo(h, wp, W[t]) + M.es(h_fut[t], W[t])
        h, wp = h_fut[t], W[t]
    return L


class _RecocidoOraculoHist(Recocido):
    def __init__(self, M, h_fut, **kw):
        super().__init__(M, **kw)
        self.h_fut = h_fut

    def objetivo(self, h0, w0, b0, plan, Z, Ub):
        self.evaluaciones += 1
        return _perdida_historica(self.M, h0, w0, pesos_de_plan(w0, plan), self.h_fut)


def episodio(politica, M_plan, ventana, mundo="adversarial", semilla=0, p_eval=C.P_ADV, b_eval=1.0,
             tipo="voraz", obs_b="exacta", media_d2_pos=0.0, iter_recocido=None, traza=True,
             al_paso=None):
    """Corre una política en una ventana. al_paso(paso) se llama al cerrar cada día (lo usa la demo)."""
    fecha, h0, h_fut, _ = ventana
    M_eval = dataclasses.replace(M_plan, b_escala=M_plan.b_escala * b_eval)   # modelo del mundo
    Z, Ub = sorteos(semilla, T=C.T, N=M_plan.N)       # ruido y uniformes del ataque, comunes a todas
    w = arranque(M_plan, h0)                          # cartera inicial, igual para todas las políticas
    s = EstadoAgente(t=0, h=h0.copy(), w=w, b_hat=M_plan.B)

    umbral_rotar = float(politica.split("_u")[1]) / 100 if "_u" in politica else 0.0
    agente = Agente(M_plan, profundidad=2 if politica.startswith("d2") else 1, media_d2_pos=media_d2_pos,
                    adaptativo=politica.endswith("_adapt"), umbral_rotar=umbral_rotar)
    b_real = M_eval.B                                 # presupuesto real del adversario
    plan, total, pasos, viol, es_dias = None, 0.0, [], 0, []   # viol: días fuera del mandato
    it = iter_recocido or iteraciones_recocido(M_plan)

    for t in range(C.T):
        # cada política decide w2, los pesos de hoy; info trae los valores del árbol si hay árbol
        info = None
        if politica == "estatica":
            plan = plan if plan is not None else np.tile(estatica_t0(M_plan, h0, w), (C.T, 1))
            w2 = plan[t]
        elif politica == "predictiva":
            w2 = predictiva(M_plan, s.h, s.w)
        elif politica.startswith("robusta"):
            H = 1 if politica == "robusta1" else int(politica[-1])
            w2 = robusta(M_plan, s.h, s.w, s.b_hat, H)
        elif politica in ("d1", "d2", "d1_adapt", "d2_adapt") or politica.startswith("d2_u"):
            w2, info = agente.deliberar(s)
        elif politica.startswith("recocido"):
            if plan is None:
                if politica == "recocido_modelo":
                    Zs, Us = escenarios_modelo(S_RECOCIDO, N=M_plan.N)
                    plan, _ = Recocido(M_plan, iteraciones=it).planificar(h0, w, M_plan.B, Zs, Us)
                elif mundo == "adversarial":
                    R = Recocido(M_eval, p_plan=p_eval, iteraciones=it)
                    plan, _ = R.planificar(h0, w, M_eval.B, Z[None], Ub[None])
                else:
                    R = _RecocidoOraculoHist(M_plan, h_fut, iteraciones=it)
                    plan, _ = R.planificar(h0, w, M_plan.B, Z[None], Ub[None])
            w2 = plan[t]
        else:
            raise ValueError(politica)

        viol += not en_mandato(w2)
        c = M_eval.costo(s.h, s.w, w2)

        shock, gasto = None, 0.0
        if mundo == "adversarial":
            m = M_eval.pron(s.h)
            activo = Ub[t] < p_eval and (tipo == "voraz" or t >= C.T - 3)
            i = None
            if activo:
                i = max(M_eval.factibles(b_real), key=lambda k: M_eval.es(M_eval.aplicar(m, k), w2))
            h1 = M_eval.aplicar(m, i) + M_eval.L @ Z[t]
            gasto = M_eval.gasto(i)
            b_real = max(0.0, b_real - gasto)
            shock = None if i is None else [C.MERCADOS[i[0]] if i[0] < len(C.MERCADOS) else i[0], i[1]]
            obs = gasto if obs_b == "exacta" else None
        else:
            h1, obs = h_fut[t], None

        perdida = M_eval.es(h1, w2)
        es_dias.append(perdida)
        total += c + perdida
        if traza:
            pasos.append(TZ.paso(fecha, t, mundo, politica, s, w2, info, M_plan,
                                 h1, gasto, c, perdida, shock))
            if al_paso is not None:
                al_paso(pasos[-1])
        s = agente.percibir(s, h1, w2, gasto_observado=obs)

    return {"ventana": fecha, "politica": politica, "mundo": mundo, "L": total, "es_dias": es_dias,
            "violaciones_mandato": viol, "pasos": pasos}


def _correr(args):
    return episodio(*args[0], **args[1])


def correr(politicas, M_plan, vents, mundo, pool=None, semilla0=1000, **kw):
    """Corre cada política en cada ventana con la semilla semilla0 + j (la misma para todas)."""
    tareas = [((p, M_plan, v, mundo, semilla0 + j), kw) for p in politicas for j, v in enumerate(vents)]
    res = (pool.map(_correr, tareas, chunksize=1) if pool else list(map(_correr, tareas)))
    return res
