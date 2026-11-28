"""Demo del agente en la terminal: corre una ventana y muestra el ciclo de cada día.

  uv run python -m agente.demo --fecha 2020-03-02 --mundo adversarial --c0 0.008 --p 0.5
  uv run python -m agente.demo --fecha 2016-06-20 --mundo historico --todo
  uv run python -m agente.demo --traza experimentos/validacion/trazas/principal_c0_0.004_historico_d2.jsonl
  uv run python -m agente.demo --fecha 2022-03-04 --cartera "SP500=40,SX5E=20,N225=10,BVSP=10,IPSA=0"
  uv run python -m agente.demo --fecha 2022-03-04 --piso 0.5 --tope 0.5

Cada día muestra lo que el agente percibe, lo que cree sobre el presupuesto del adversario, las
tres mejores jugadas que encontró en el árbol, lo que hace y cómo responde el mundo. Al final
compara su pérdida con la estática y la robusta en la misma ventana y con el mismo azar.
La semilla de cada ventana es la misma que usa agente.reproducir, así que una ventana de
validación da los mismos números que su traza guardada.

Con --cartera la ventana parte desde la cartera indicada en vez de la de mínimo ES. Con --piso,
--techo, --tope y --paso cambian las reglas del mandato solo durante la demo; los resultados del
informe usan las de config.py. Las tres políticas parten de la misma cartera y juegan con las mismas
reglas.

Con --traza no calcula nada: recorre una traza JSONL ya guardada con el mismo formato.
"""
import argparse
import contextlib
import json
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import evaluar as EV
from .calibracion import calibrar
from .datos import cargar, ventanas
from .entorno import Modelo, en_mandato
from .evaluar import episodio

CONJUNTOS = {"desarrollo": (C.INICIO, C.FIN_DEV), "validacion": (C.FIN_DEV, C.FIN_VAL),
             "extremo": (C.FIN_VAL, C.FIN_EXTREMO), "prueba": (C.FIN_EXTREMO, C.FIN_PRUEBA)}
SEMILLA0 = 1000                      # la misma que agente.evaluar.correr

COLOR = sys.stdout.isatty()


def negrita(texto):
    return f"\033[1m{texto}\033[0m" if COLOR else texto


def pc(x, dec=2):
    """0,0071 → '0,71 %'."""
    return f"{100 * x:.{dec}f} %".replace(".", ",")


def num(x, dec=1):
    return f"{x:.{dec}f}".replace(".", ",")


def movimiento(w_antes, w_despues):
    """Diferencia entre dos carteras en puntos porcentuales: '-10 SP500 +10 IPSA' o 'mantener'."""
    cambio = np.round(np.asarray(w_despues) - np.asarray(w_antes), 2)
    partes = [f"{'+' if c > 0 else ''}{int(round(100 * c))} {C.MERCADOS[i]}"
              for i, c in enumerate(cambio) if c]
    return " ".join(partes) if partes else "mantener"


def cartera(w):
    w = np.asarray(w)
    detalle = "  ".join(f"{m} {int(round(100 * x))}" for m, x in zip(C.MERCADOS, w))
    return f"{detalle}   (invertido {int(round(100 * w.sum()))} %)"


def shocks_admitidos(b):
    """Cuántos shocks caben en el presupuesto b (cada uno cuesta k² K_DELTA²)."""
    return C.N * sum(k ** 2 * C.K_DELTA ** 2 <= b + 1e-9 for k in C.NIVELES)


REGLAS = ("PISO", "TECHO", "TOPE", "PASO")


def leer_cartera(texto):
    """'SP500=40,SX5E=20,IPSA=10' → pesos en fracción; los mercados que faltan quedan en 0."""
    w = np.zeros(C.N)
    for parte in texto.split(","):
        nombre, _, valor = parte.partition("=")
        nombre = nombre.strip().upper()
        if nombre not in C.MERCADOS:
            raise SystemExit(f"Mercado desconocido: {nombre}. Usa {', '.join(C.MERCADOS)}.")
        w[C.MERCADOS.index(nombre)] = float(valor) / 100
    return w


def describir_reglas():
    return (f"invertido entre {int(round(100 * C.PISO))} y {int(round(100 * C.TECHO))} %, a lo más"
            f" {int(round(100 * C.TOPE))} % por mercado, pasos de {int(round(100 * C.PASO))} pp")


@contextlib.contextmanager
def reglas_demo(a):
    """Cambia el mandato y la cartera inicial mientras dura la demo y después deja todo como estaba."""
    antes = {r: getattr(C, r) for r in REGLAS}
    arranque_original = EV.arranque
    try:
        for r in REGLAS:
            valor = getattr(a, r.lower(), None)
            if valor is not None:
                setattr(C, r, valor)
        if not (0 < C.PASO <= C.TOPE and C.PISO <= C.TECHO <= min(1.0, C.N * C.TOPE)):
            raise SystemExit(f"Reglas inconsistentes: {describir_reglas()}.")
        if a.cartera:
            w0 = leer_cartera(a.cartera)
            if not en_mandato(w0):
                raise SystemExit(f"La cartera {cartera(w0)} no cumple el mandato ({describir_reglas()}).")
            EV.arranque = lambda M, h0: w0.copy()
        yield any(getattr(C, r) != antes[r] for r in REGLAS)
    finally:
        for r, valor in antes.items():
            setattr(C, r, valor)
        EV.arranque = arranque_original


class Pantalla:
    """Imprime los pasos de un episodio y decide cuándo pausar."""

    def __init__(self, B=None, b_mundo=None, pausar=True):
        self.B = B                   # presupuesto calibrado (para mostrar B̂ "de B")
        self.b_mundo = b_mundo       # presupuesto real del adversario, si se conoce
        self.pausar = pausar
        self.acumulada = 0.0

    def __call__(self, p):
        self.mostrar(p)
        if self.pausar and p["t"] < C.T - 1:
            self.esperar(p["t"] + 2)

    def esperar(self, dia):
        try:
            r = input(f"[Enter: día {dia} · t: correr el resto · q: salir] ").strip().lower()
        except EOFError:
            r = "t"
        if r == "t":
            self.pausar = False
        elif r == "q":
            raise KeyboardInterrupt

    def mostrar(self, p):
        per, est, dec, res = p["percibido"], p["estado"], p["decision"], p["resultado"]
        print()
        print(negrita(f"Día {p['t'] + 1} de {C.T}"))

        vol = "  ".join(f"{m} {pc(v, 1)}" for m, v in zip(C.MERCADOS, per["vol"]))
        print(f"  percibe   vol  {vol}")
        if per["sorpresa"] is not None:
            e = np.asarray(per["sorpresa"])
            i = int(np.argmax(e))
            if e[i] > 0:
                print(f"            vol sobre lo pronosticado: {C.MERCADOS[i]} +{pc(np.exp(e[i]) - 1, 0)}")

        de_B = f" de {num(self.B)}" if self.B is not None else ""
        n = shocks_admitidos(est["b_hat"])
        print(f"  cree      B̂ = {num(est['b_hat'])}{de_B}: el mercado puede responder con calma"
              f" o {n} shocks")

        if "mejores_3" in dec:
            print(f"  busca     {dec['n_acciones']} jugadas legales, {num(dec['segundos'], 2)} s")
            for k, j in enumerate(dec["mejores_3"], 1):
                print(f"            {k}. {movimiento(est['w'], j['w']):24s} valor {j['valor']:.5f}")

        print(f"  actúa     {movimiento(est['w'], dec['w'])}")
        print(f"            cartera  {cartera(dec['w'])}")

        if p["mundo"] == "adversarial":
            if res["shock"] is None:
                print("  mundo     calma")
            else:
                mercado, k = res["shock"]
                quedan = ""
                if self.b_mundo is not None:
                    self.b_mundo = max(0.0, self.b_mundo - res["gasto"])
                    quedan = f" → al adversario le quedan {num(self.b_mundo)}"
                print(f"  mundo     shock {num(k).replace(',0', '')}Δ en {mercado}, gasta"
                      f" {num(res['gasto'])}{quedan}")
        else:
            print("  mundo     volatilidad real del día siguiente (sin adversario)")

        self.acumulada += res["es"] + res["costo"]
        print(f"  pérdida   ES {pc(res['es'])}   costo {pc(res['costo'])}   acumulada {pc(self.acumulada)}")


def buscar_ventana(h, r, fecha):
    """La ventana que empieza más cerca de la fecha pedida, con su conjunto y su índice."""
    objetivo = pd.Timestamp(fecha)
    mejor = None
    for nombre, (desde, hasta) in CONJUNTOS.items():
        for j, v in enumerate(ventanas(h, r, desde, hasta)):
            dist = abs(pd.Timestamp(v[0]) - objetivo)
            if mejor is None or dist < mejor[0]:
                mejor = (dist, nombre, j, v)
    return mejor[1:]


def en_vivo(a):
    with reglas_demo(a) as reglas_cambiadas:
        _en_vivo(a, reglas_cambiadas)


def _en_vivo(a, reglas_cambiadas=False):
    h, r = cargar()
    cal = calibrar(h, r)
    conjunto, j, v = buscar_ventana(h, r, a.fecha)
    semilla = a.semilla if a.semilla is not None else SEMILLA0 + j
    M = Modelo(cal, c0=a.c0, p_adv=a.p_agente)
    agente = f"d{a.profundidad}"
    kw = {"mundo": a.mundo, "semilla": semilla, "p_eval": a.p, "b_eval": a.b, "tipo": a.tipo,
          "obs_b": a.obs, "media_d2_pos": cal.media_d2_pos}

    if v[0] != a.fecha:
        print(f"No hay ventana que empiece el {a.fecha}; uso la más cercana.")
    print(negrita(f"Ventana {v[0]} ({conjunto}) · mundo {a.mundo} · agente {agente}"))
    print(f"  c0 = {a.c0}   p del mundo = {a.p}   p que supone el agente = {a.p_agente}"
          f"   presupuesto = {a.b} × B   semilla {semilla}")
    print(f"  B calibrado = {num(M.B)}; shocks de 0,5Δ, Δ y 2Δ cuestan 1, 4 y 16")
    aviso = "   (distinto al del informe)" if reglas_cambiadas else ""
    print(f"  mandato: {describir_reglas()}{aviso}")
    origen = "indicada con --cartera" if a.cartera else "la de menor ES el primer día"
    print(f"  cartera inicial ({origen}): {cartera(EV.arranque(M, v[1]))}")

    b_mundo = M.B * a.b if a.mundo == "adversarial" else None
    pantalla = Pantalla(B=M.B, b_mundo=b_mundo, pausar=not a.todo)
    try:
        x = episodio(agente, M, v, al_paso=pantalla, **kw)
    except KeyboardInterrupt:
        print("\nDemo detenida.")
        return

    print()
    igual = "mismo azar" if a.mundo == "adversarial" else "mismos días reales"
    print(negrita(f"Resumen de la ventana ({igual} para las tres políticas)"))
    Ls = {agente: x["L"]}
    for pol in ("estatica", "robusta1"):
        Ls[pol] = episodio(pol, M, v, traza=False, **kw)["L"]
    print("  " + "   ".join(f"{pol} {pc(L)}" for pol, L in Ls.items()))
    for pol in ("estatica", "robusta1"):
        mejora = (Ls[pol] - Ls[agente]) / Ls[pol]
        print(f"  {agente} contra {pol}: {'+' if mejora >= 0 else ''}{pc(mejora, 1)}")
    print(f"  días fuera del mandato: {x['violaciones_mandato']}")


def visor(a):
    pasos = [json.loads(l) for l in open(a.traza)]
    if a.ventana:
        pasos = [p for p in pasos if p["ventana"] == a.ventana]
    if not pasos:
        raise SystemExit("La traza no tiene pasos para esa ventana.")
    primero = pasos[0]
    pasos = [p for p in pasos if p["ventana"] == primero["ventana"] and p["politica"] == primero["politica"]]
    print(negrita(f"Traza {primero['ventana']} · mundo {primero['mundo']} · política {primero['politica']}"))
    pantalla = Pantalla(pausar=not a.todo)
    try:
        for p in pasos:
            pantalla(p)
    except KeyboardInterrupt:
        print("\nVisor detenido.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Demo del agente, día por día.")
    ap.add_argument("--fecha", default="2020-03-02", help="inicio de la ventana (se usa la más cercana)")
    ap.add_argument("--mundo", default="adversarial", choices=["adversarial", "historico"])
    ap.add_argument("--profundidad", type=int, default=2, choices=[1, 2])
    ap.add_argument("--c0", type=float, default=C.C0_CONFIRMATORIO, help="costo de rotar")
    ap.add_argument("--p", type=float, default=C.P_ADV, help="probabilidad de ataque del mundo")
    ap.add_argument("--p-agente", type=float, default=C.P_ADV, help="probabilidad que supone el agente")
    ap.add_argument("--b", type=float, default=1.0, help="presupuesto del adversario, en veces B")
    ap.add_argument("--tipo", default="voraz", choices=["voraz", "guarda"])
    ap.add_argument("--obs", default="exacta", choices=["exacta", "ruidosa"],
                    help="si el agente ve el gasto del adversario o lo infiere")
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--cartera", default=None,
                    help="cartera inicial en %%, por ejemplo 'SP500=40,SX5E=20,N225=10,BVSP=10,IPSA=0'")
    ap.add_argument("--piso", type=float, default=None, help=f"mínimo invertido (por defecto {C.PISO})")
    ap.add_argument("--techo", type=float, default=None, help=f"máximo invertido (por defecto {C.TECHO})")
    ap.add_argument("--tope", type=float, default=None, help=f"máximo por mercado (por defecto {C.TOPE})")
    ap.add_argument("--paso", type=float, default=None, help=f"tamaño de cada movimiento (por defecto {C.PASO})")
    ap.add_argument("--todo", action="store_true", help="corre los 10 días sin pausar")
    ap.add_argument("--traza", default=None, help="recorre una traza JSONL guardada")
    ap.add_argument("--ventana", default=None, help="con --traza, la ventana a mostrar")
    a = ap.parse_args(argv)
    if a.traza:
        visor(a)
    else:
        en_vivo(a)


if __name__ == "__main__":
    main()
