"""Pruebas del agente: búsqueda, hoja y ciclo de percepción."""
import dataclasses

import numpy as np
import pytest

from agente import config as C
from agente.agente import Agente, Buscador, EstadoAgente, decidir_d2, valores_d2
from agente.calibracion import calibrar
from agente.datos import cargar
from agente.entorno import Modelo, grilla_mandato, legales


@pytest.fixture(scope="module")
def cal():
    return calibrar(*cargar())


def estados(cal, n, semilla=0, b=None):
    rng = np.random.default_rng(semilla)
    G = grilla_mandato()
    L = np.linalg.cholesky(cal.s_eps)
    out = []
    for _ in range(n):
        h = cal.mu + 3 * L @ rng.standard_normal(C.N)
        w = G[rng.integers(len(G))].astype(float)
        out.append((h, w, b if b is not None else rng.uniform(0, cal.B)))
    return out


def robusta(M, h, w, b):
    return min(legales(w), key=lambda w2: M.costo(h, w, w2) + M.peor_es(h, w2, b))


def test_d2_vectorizada_igual_a_recursiva(cal):
    """Con un solo nivel de shock, valores_d2 da los mismos valores que el árbol recursivo de profundidad 2."""
    M = Modelo(cal, c0=0.004, niveles=(1.0,))
    for h, w, b in estados(cal, 3, semilla=1):
        _, vr, val_r = Buscador(M, 2).decidir(h, w, b)
        acc, vv = valores_d2(M, h, w, b)
        rec = {tuple(a.round(6)): v for v, a in val_r}
        for a, v in zip(acc, vv):
            assert v == pytest.approx(rec[tuple(a.round(6))], abs=1e-10)


def test_proposicion_d1_es_robusta_con_medio_costo(cal):
    """Con φ = 0 y presupuesto que no se activa, el valor de d1 es −(c + 2 R_b(w)) y d1 elige
    la misma acción que la regla robusta con c0/2. La hoja amortiza el costo de rotar sobre dos días."""
    cal0 = dataclasses.replace(cal, phi=np.zeros_like(cal.phi))
    M = Modelo(cal0, c0=0.004)
    Mmedio = Modelo(cal0, c0=0.002)
    b = 1e6                                       # todo shock cabe hoy y mañana
    for h, w, _ in estados(cal, 30, semilla=2, b=b):
        w1, _, _ = Buscador(M, 1).decidir(h, w, b)
        assert np.allclose(w1, robusta(Mmedio, h, w, b))


def test_valor_no_sube_con_el_presupuesto(cal):
    """A_MIN(b) crece con b, así que el valor para el gestor no puede subir (monotonía en B̂)."""
    M = Modelo(cal, c0=0.004)
    for h, w, _ in estados(cal, 10, semilla=3):
        vs = [Buscador(M, 1).decidir(h, w, b)[1] for b in (0.0, 4.0, 16.0, 40.0, 80.0)]
        assert all(x >= y - 1e-12 for x, y in zip(vs, vs[1:]))


def test_ciclo_del_agente_actualiza_creencia(cal):
    M = Modelo(cal, c0=0.004)
    ag = Agente(M, profundidad=1, media_d2_pos=cal.media_d2_pos)
    s = EstadoAgente(t=0, h=cal.mu, w=np.array([0.2, 0.2, 0.2, 0.1, 0.1]), b_hat=M.B)
    w2, info = ag.deliberar(s)
    assert set(info) >= {"valor_raiz", "mejores_3", "n_acciones", "segundos"}
    calma = ag.percibir(s, M.pron(s.h), w2)                    # sorpresa nula: no gasta
    assert calma.b_hat == pytest.approx(M.B)
    estres = ag.percibir(s, M.pron(s.h) + 3 * np.sqrt(np.diag(cal.s_eps)), w2)
    assert estres.b_hat < M.B
    adv = ag.percibir(s, M.pron(s.h), w2, gasto_observado=16.0)
    assert adv.b_hat == pytest.approx(M.B - 16.0)
