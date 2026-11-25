"""Pruebas de las líneas base y de la simulación de secuencias."""
import dataclasses

import numpy as np
import pytest

from agente import config as C
from agente.calibracion import calibrar
from agente.datos import cargar
from agente.entorno import Modelo, en_mandato, grilla_mandato
from agente.lineas_base import (MOV, Recocido, escenarios_modelo, estatica_t0, pesos_de_plan,
                                predictiva, robusta)
from agente.mundo import simular_secuencia, sorteos


@pytest.fixture(scope="module")
def M():
    return Modelo(calibrar(*cargar()), c0=0.004)


@pytest.fixture(scope="module")
def w0(M):
    m = M.pron(M.mu)
    return min(grilla_mandato(), key=lambda x: M.es(m, x)).astype(float)


def test_robusta_sin_adversario_es_la_predictiva(M, w0):
    M0 = dataclasses.replace(M, p_adv=0.0)
    h = M.mu + 0.3
    assert np.allclose(robusta(M0, h, w0, M.B), predictiva(M0, h, w0))


def test_robusta_amortizada_en_el_limite_ignora_el_costo(M):
    """Con H muy grande el costo deja de pesar y la regla elige la acción de menor ES robusto."""
    from agente.entorno import legales
    rng = np.random.default_rng(0)
    G = grilla_mandato()
    for _ in range(20):
        w = G[rng.integers(len(G))].astype(float)
        h = M.mu + rng.normal(0, 0.4, C.N)
        sin_costo = min(legales(w), key=lambda w2: M.peor_es(h, w2, M.B))
        assert np.allclose(robusta(M, h, w, M.B, 1e12), sin_costo)


def test_estatica_queda_en_el_mandato(M, w0):
    assert en_mandato(estatica_t0(M, M.mu, w0))


def test_simulacion_vectorizada_igual_a_bucle(M, w0):
    """La pérdida de una secuencia en S escenarios coincide con un bucle día a día."""
    W = pesos_de_plan(w0, [3, 0, 12, 0, 0, 5, 0, 0, 0, 0])
    Z, Ub = sorteos(7)
    Lv = simular_secuencia(M, M.mu, w0, M.B, W, Z[None], Ub[None], 1.0)[0]
    h, b, wp, L = M.mu.copy(), M.B, w0, 0.0
    for t in range(C.T):
        L += M.costo(h, wp, W[t])
        m = M.pron(h)
        i = max(M.factibles(b), key=lambda k: M.es(M.aplicar(m, k), W[t]))
        h = M.aplicar(m, i) + M.L @ Z[t]
        b = max(0.0, b - M.gasto(i))
        L += M.es(h, W[t])
        wp = W[t]
    assert Lv == pytest.approx(L, rel=1e-12)


def test_plan_respeta_mandato_y_es_lazo_abierto(M, w0):
    """Repetir cualquier movimiento de MOV los T días deja la cartera dentro del mandato cada día."""
    for k in range(len(MOV)):
        assert all(en_mandato(w) for w in pesos_de_plan(w0, [k] * C.T))


def test_recocido_mejora_a_mantener(M, w0):
    Z, Ub = escenarios_modelo(16)
    R = Recocido(M, iteraciones=300)
    W, f = R.planificar(M.mu + 0.5, w0, M.B, Z, Ub)
    base = simular_secuencia(M, M.mu + 0.5, w0, M.B, np.tile(w0, (C.T, 1)), Z, Ub, C.P_ADV).mean()
    assert f <= base + 1e-12
    assert R.evaluaciones == 16 * 301
