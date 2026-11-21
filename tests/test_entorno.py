"""Pruebas de la calibración y del modelo del mercado."""
import numpy as np
import pandas as pd
import pytest

from agente import config as C
from agente.calibracion import Calibracion, calibrar
from agente.datos import cargar
from agente.entorno import Modelo, en_mandato, grilla_mandato, legales


# ---------- calibración ----------
def test_var_recupera_parametros_simulados():
    rng = np.random.default_rng(0)
    phi = np.diag([0.9, 0.8, 0.7])
    mu = np.array([-4.5, -4.0, -4.2])
    S = np.array([[0.05, 0.02, 0.01], [0.02, 0.06, 0.015], [0.01, 0.015, 0.04]])
    h = np.zeros((20000, 3))
    h[0] = mu
    E = rng.multivariate_normal(np.zeros(3), S, size=20000)
    for t in range(1, 20000):
        h[t] = mu + phi @ (h[t - 1] - mu) + E[t]
    idx = pd.bdate_range("1990-01-01", periods=20000)
    H = pd.DataFrame(h, index=idx)
    R = pd.DataFrame(rng.normal(size=(20000, 3)), index=idx)
    cal = calibrar(H, R, fin="2100-01-01")
    assert np.allclose(cal.phi, phi, atol=0.02)
    assert np.allclose(cal.mu, mu, atol=0.05)
    assert np.allclose(cal.s_eps, S, atol=0.005)


def test_calibracion_real_es_estable_y_positiva():
    h, r = cargar()
    cal = calibrar(h, r)
    assert cal.radio_espectral < 1
    assert cal.B > 0
    assert np.all(np.linalg.eigvalsh(cal.s_eps) > 0)


def test_guardar_y_leer(tmp_path):
    h, r = cargar()
    cal = calibrar(h, r)
    cal.guardar(tmp_path / "c.json")
    cal2 = Calibracion.leer(tmp_path / "c.json")
    assert np.allclose(cal.phi, cal2.phi) and cal.B == cal2.B


# ---------- entorno ----------
@pytest.fixture(scope="module")
def M():
    h, r = cargar()
    return Modelo(calibrar(h, r), c0=0.004)


def test_costo_de_shock_es_k2_kdelta2(M):
    for (i, k), (_, c) in M.shocks.items():
        assert c == pytest.approx(k ** 2 * C.K_DELTA ** 2)


def test_factibles_respeta_presupuesto(M):
    assert M.factibles(0.0) == [None]
    assert len(M.factibles(np.inf)) == 1 + C.N * len(C.NIVELES)


def test_es_homogeneo_de_grado_uno_en_w(M):
    h, w = M.mu, np.full(C.N, 0.16)
    assert M.es(h, 2 * w) == pytest.approx(2 * M.es(h, w))


def test_costo_cero_si_no_rota(M):
    w = np.full(C.N, 0.16)
    assert M.costo(M.mu, w, w) == 0.0


def test_peor_es_mezcla_p(M):
    h, w = M.mu, np.full(C.N, 0.16)
    m = M.pron(h)
    peor = max(M.es(M.aplicar(m, i), w) for i in M.factibles(M.B))
    assert M.peor_es(h, w, M.B) == pytest.approx(C.P_ADV * peor + (1 - C.P_ADV) * M.es(m, w))


def test_legales_dentro_del_mandato_y_a_lo_mas_31():
    for w in grilla_mandato():
        acc = legales(w.astype(float))
        assert all(en_mandato(a) for a in acc)
        assert len(acc) <= 1 + 2 * C.N + C.N * (C.N - 1)


def test_puntos_sigma_reproducen_covarianza(M):
    P = np.array(M.sigma_pts)
    assert np.allclose(P.mean(0), 0)
    assert np.allclose(P.T @ P / len(P), M.s_eps)
