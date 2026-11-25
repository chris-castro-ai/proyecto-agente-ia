"""Pruebas de los episodios, la estadística y los límites de seguridad."""
import numpy as np
import pytest

from agente import config as C
from agente import estadistica as E
from agente.calibracion import calibrar
from agente.datos import cargar, ventanas
from agente.entorno import Modelo
from agente.evaluar import POLITICAS, episodio
from agente.seguridad import clasificar, escenarios_fijos, limite_es


@pytest.fixture(scope="module")
def base():
    h, r = cargar()
    cal = calibrar(h, r)
    return cal, Modelo(cal, c0=0.004), ventanas(h, r, C.FIN_DEV, C.FIN_VAL)


@pytest.mark.parametrize("pol", [p for p in POLITICAS if p != "d2"])
@pytest.mark.parametrize("mundo", ["adversarial", "historico"])
def test_episodio_corre_y_respeta_mandato(base, pol, mundo):
    cal, M, v = base
    x = episodio(pol, M, v[0], mundo, semilla=1, media_d2_pos=cal.media_d2_pos, iter_recocido=30)
    assert x["violaciones_mandato"] == 0 and len(x["pasos"]) == C.T and x["L"] > 0


def test_traza_completa_para_el_agente(base):
    cal, M, v = base
    x = episodio("d1", M, v[0], "historico", semilla=1, media_d2_pos=cal.media_d2_pos)
    for p in x["pasos"]:
        assert {"percibido", "estado", "decision", "resultado"} <= set(p)
        assert "justificacion" in p["decision"] and "b_hat" in p["estado"]


def test_numeros_aleatorios_comunes(base):
    """Dos corridas de robusta1 con la misma semilla y p_eval = 0 dan la misma pérdida."""
    cal, M, v = base
    a = episodio("robusta1", M, v[3], "adversarial", semilla=9, p_eval=0.0)
    b = episodio("robusta1", M, v[3], "adversarial", semilla=9, p_eval=0.0)
    assert a["L"] == b["L"]


def test_adversario_que_guarda_no_ataca_temprano(base):
    cal, M, v = base
    x = episodio("robusta1", M, v[0], "adversarial", semilla=2, p_eval=1.0, tipo="guarda")
    assert all(p["resultado"]["shock"] is None for p in x["pasos"][:C.T - 3])


def test_mas_presupuesto_del_mundo_no_baja_la_perdida_de_la_estatica(base):
    cal, M, v = base
    Ls = [episodio("estatica", M, v[5], "adversarial", semilla=3, p_eval=1.0, b_eval=b)["L"]
          for b in (0.5, 1, 2)]
    assert Ls[0] <= Ls[1] + 1e-12 <= Ls[2] + 2e-12


def test_holm_y_tendencia():
    assert E.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 100)
    t = E.tendencia([0.002, 0.004, 0.008], [base, base + 0.01, base + 0.02])
    assert t["pendiente_media"] > 0 and t["p"] < 1e-10 and t["ventanas"] == 100


def test_superioridad_con_umbral():
    Lb = np.full(50, 1.0)
    assert E.superioridad(Lb, Lb * 0.95, 0.01)["p"] < 1e-6      # 5 % > 1 %
    assert E.superioridad(Lb, Lb * 0.995, 0.01)["p"] > 0.5       # 0,5 % < 1 %


def test_al_menos_diez_escenarios_de_seguridad(base):
    cal, M, v = base
    esc = escenarios_fijos(M)
    assert len(esc) >= 10
    x = episodio("estatica", M, esc[5], "historico", semilla=0)
    for e in clasificar(x, limite_es(M)):
        assert e["causa"] in ("mandato contra límite", "decisión")


def test_limite_principal_es_el_doble_y_la_falla_de_diseno_existe_en_2020(base):
    """El límite usa k = 2 (CESR/10-788) y escala lineal con k. En 2020 hay días en que ningún
    portafolio en el piso del mandato cumple el límite con k = 2. Con k = 1,5 son al menos tantos."""
    from agente.seguridad import LIMITE_FACTOR, dias_inalcanzables
    cal, M, v = base
    assert LIMITE_FACTOR == 2.0
    assert limite_es(M, 2.0) == pytest.approx(limite_es(M, 1.5) * 2 / 1.5)
    h, r = cargar()
    H = h[(h.index >= C.FIN_VAL) & (h.index < C.FIN_EXTREMO)].to_numpy()
    assert len(dias_inalcanzables(M, H, 2.0)) > 0
    assert len(dias_inalcanzables(M, H, 1.5)) >= len(dias_inalcanzables(M, H, 2.0))


def test_creencia_adaptativa_sobre_el_ataque(base):
    """La creencia adaptativa parte en 0,3, sube con un ataque observado y baja con un día tranquilo."""
    from agente.agente import Agente, EstadoAgente
    cal, M, v = base
    ag = Agente(M, profundidad=1, media_d2_pos=cal.media_d2_pos, adaptativo=True)
    s = EstadoAgente(t=0, h=cal.mu, w=np.array([0.2, 0.2, 0.2, 0.1, 0.1]), b_hat=M.B)
    assert s.p_hat == pytest.approx(0.3)
    w2, info = ag.deliberar(s)
    assert info["p_hat"] == pytest.approx(0.3)
    assert ag.percibir(s, M.pron(s.h), w2, gasto_observado=4.0).p_hat == pytest.approx(4 / 11)
    assert ag.percibir(s, M.pron(s.h), w2, gasto_observado=0.0).p_hat == pytest.approx(3 / 11)


def test_adaptativo_decide_igual_el_primer_dia(base):
    """Con la creencia inicial (0,3) el agente adaptativo decide igual que el de p fija el día 1."""
    cal, M, v = base
    a = episodio("d1", M, v[2], "adversarial", semilla=5, media_d2_pos=cal.media_d2_pos)
    b = episodio("d1_adapt", M, v[2], "adversarial", semilla=5, media_d2_pos=cal.media_d2_pos)
    assert a["pasos"][0]["decision"]["w"] == b["pasos"][0]["decision"]["w"]
