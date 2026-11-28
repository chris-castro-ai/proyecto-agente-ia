"""Pruebas de la demo y del visor de trazas."""
import contextlib
import io
import json

import pytest

from agente import config as C
from agente import demo
from agente.calibracion import calibrar
from agente.datos import cargar
from agente.entorno import Modelo
from agente.evaluar import episodio


def correr(argv):
    salida = io.StringIO()
    with contextlib.redirect_stdout(salida):
        demo.main(argv)
    return salida.getvalue()


def test_demo_muestra_los_diez_dias_y_la_perdida_del_episodio():
    texto = correr(["--fecha", "2014-04-02", "--mundo", "historico", "--profundidad", "1", "--todo"])
    assert all(f"Día {t} de {C.T}" in texto for t in range(1, C.T + 1))

    h, r = cargar()
    cal = calibrar(h, r)
    conjunto, j, v = demo.buscar_ventana(h, r, "2014-04-02")
    x = episodio("d1", Modelo(cal, c0=C.C0_CONFIRMATORIO), v, "historico", semilla=demo.SEMILLA0 + j,
                 media_d2_pos=cal.media_d2_pos, traza=False)
    assert f"d1 {demo.pc(x['L'])}" in texto


def test_visor_recorre_una_traza_guardada(tmp_path):
    h, r = cargar()
    cal = calibrar(h, r)
    _, _, v = demo.buscar_ventana(h, r, "2014-04-02")
    x = episodio("robusta1", Modelo(cal, c0=0.004), v, "adversarial", semilla=1)
    ruta = tmp_path / "traza.jsonl"
    ruta.write_text("".join(json.dumps(p) + "\n" for p in x["pasos"]))
    texto = correr(["--traza", str(ruta), "--todo"])
    assert f"Día {C.T} de {C.T}" in texto


@pytest.mark.parametrize("antes, despues, esperado", [
    ([0.2, 0.2, 0.2, 0.1, 0.1], [0.2, 0.2, 0.2, 0.1, 0.1], "mantener"),
    ([0.3, 0.2, 0.2, 0.0, 0.1], [0.2, 0.2, 0.2, 0.0, 0.2], "-10 SP500 +10 IPSA"),
])
def test_movimiento_en_puntos(antes, despues, esperado):
    assert demo.movimiento(antes, despues) == esperado


def test_cartera_inicial_y_mandato_vuelven_a_su_valor_al_terminar():
    reglas = (C.PISO, C.TECHO, C.TOPE, C.PASO)
    texto = correr(["--fecha", "2014-04-02", "--mundo", "historico", "--profundidad", "1", "--todo",
                    "--cartera", "SP500=40,SX5E=20,N225=10,BVSP=10", "--piso", "0.6"])
    assert "SP500 40  SX5E 20  N225 10  BVSP 10  IPSA 0" in texto
    assert "distinto al del informe" in texto
    assert (C.PISO, C.TECHO, C.TOPE, C.PASO) == reglas
    assert demo.EV.arranque.__name__ == "arranque"


def test_cartera_fuera_del_mandato_se_rechaza():
    with pytest.raises(SystemExit, match="no cumple el mandato"):
        correr(["--cartera", "SP500=50,SX5E=40", "--todo"])
