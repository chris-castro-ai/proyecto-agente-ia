"""Comando único: regenera la tabla principal, las pruebas de hipótesis, la seguridad y las trazas.

  uv run python -m agente.reproducir                      # validación 2014-2019 (por defecto)
  uv run python -m agente.reproducir --conjunto prueba --abrir-prueba   # 2021-2025, una sola vez

Escribe en experimentos/<conjunto>/: tabla_principal.csv, tabla_por_ventana.csv, hipotesis.json,
desajuste.csv, seguridad.json y trazas/*.jsonl (todas las ventanas y todas las políticas).
"""
import os

# un hilo de BLAS por proceso: con 10 procesos, los hilos internos de NumPy solo compiten entre sí
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import estadistica as E
from .calibracion import calibrar
from .datos import cargar, ventanas
from .entorno import Modelo
from .evaluar import POLITICAS, correr
from .seguridad import LIMITE_FACTOR, LIMITES_SENSIBILIDAD, clasificar, escenarios_fijos, limite_es
from .trazas import escribir

RAIZ = Path(__file__).resolve().parents[2]
CONJUNTOS = {"validacion": (C.FIN_DEV, C.FIN_VAL), "prueba": (C.FIN_EXTREMO, C.FIN_PRUEBA),
             "extremo": (C.FIN_VAL, C.FIN_EXTREMO)}
CRUZ = ([("p_eval", p) for p in (0.1, 0.5, 1.0)] + [("b_eval", b) for b in (0.5, 2.0)]
        + [("tipo", "guarda"), ("obs_b", "ruidosa")])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--conjunto", default="validacion", choices=CONJUNTOS)
    ap.add_argument("--abrir-prueba", action="store_true")
    ap.add_argument("--nucleos", type=int, default=10)
    ap.add_argument("--max-ventanas", type=int, default=None)
    ap.add_argument("--iter-recocido", type=int, default=None)
    ap.add_argument("--solo-seguridad", action="store_true")
    ap.add_argument("--fase", default="todo", choices=["todo", "principal", "desajuste", "seguridad"],
                    help="principal ~20 min, desajuste ~15 min, seguridad ~2 min (validación, 10 núcleos)")

    a = ap.parse_args(argv)
    if a.conjunto == "prueba" and not a.abrir_prueba:
        raise SystemExit("La prueba 2021-2025 se abre una sola vez: agrega --abrir-prueba.")

    h, r = cargar()
    cal = calibrar(h, r)
    desde, hasta = CONJUNTOS[a.conjunto]
    vents = ventanas(h, r, desde, hasta)[:a.max_ventanas]
    out = RAIZ / "experimentos" / a.conjunto
    (out / "trazas").mkdir(parents=True, exist_ok=True)
    if a.fase in ("todo", "principal"):
        for f in (out / "trazas").glob("principal_*.jsonl"):
            f.unlink()

    kw = {"media_d2_pos": cal.media_d2_pos, "iter_recocido": a.iter_recocido}
    if a.solo_seguridad or a.fase == "seguridad":
        with Pool(a.nucleos) as pool:
            seguridad(cal, h, r, out, pool, kw)
        return

    filas, L = [], {}
    with Pool(a.nucleos) as pool:
        if a.fase == "desajuste":
            desajuste(cal, vents, out, pool, kw)
            return
        for c0 in C.C0S:
            M = Modelo(cal, c0=c0)
            for mundo in ("adversarial", "historico"):
                pols = POLITICAS
                if c0 != C.C0_CONFIRMATORIO:
                    pols = [p for p in POLITICAS if not p.startswith("recocido")]
                res = correr(pols, M, vents, mundo, pool=pool, **kw)
                for x in res:
                    L.setdefault((c0, mundo, x["politica"]), []).append(x["L"])
                    escribir(x["pasos"], out / "trazas" / f"principal_c0_{c0}_{mundo}_{x['politica']}.jsonl")
                    filas.append({"c0": c0, "mundo": mundo, "politica": x["politica"],
                                  "ventana": x["ventana"],
                                  "L": x["L"], "violaciones_mandato": x["violaciones_mandato"]})

        pd.DataFrame(filas).to_csv(out / "tabla_por_ventana.csv", index=False)
        tabla = (pd.DataFrame(filas).groupby(["c0", "mundo", "politica"]).L.agg(["mean", "std", "count"])
                 .reset_index())
        tabla.to_csv(out / "tabla_principal.csv", index=False)

        hip = hipotesis(L)
        json.dump(hip, open(out / "hipotesis.json", "w"), indent=1)

        if a.fase == "todo":
            desajuste(cal, vents, out, pool, kw)
            seguridad(cal, h, r, out, pool, kw)

    print(tabla.pivot_table(index=["c0", "mundo"], columns="politica", values="mean").round(5).to_string())
    print(json.dumps(hip, indent=1))


def desajuste(cal, vents, out, pool, kw):
    """Cruz descriptiva en c0 = 0,008, cambiando un factor por vez.

    La celda base (p_eval = 0,3, B_eval = B, adversario voraz y observación exacta) está en la
    tabla principal.
    """
    M8 = Modelo(cal, c0=0.008)
    des = []
    for clave, valor in CRUZ:
        res = correr(["robusta1", "d1", "d2"], M8, vents, "adversarial", pool=pool, **kw, **{clave: valor})
        Ld = {}
        for x in res:
            Ld.setdefault(x["politica"], []).append(x["L"])
        for ag in ("d1", "d2"):
            s = E.superioridad(Ld["robusta1"], Ld[ag], C.UMBRAL)
            fila = {k: s[k] for k in ("mejora_media", "victorias", "p")}
            des.append({"factor": clave, "valor": valor, "agente": ag, **fila})
        pd.DataFrame(des).to_csv(out / "desajuste.csv", index=False)      # se guarda celda a celda
    return des


def seguridad(cal, h, r, out, pool, kw):
    """2020 histórico y adversarial + 11 escenarios fijos, con la estática, la robusta y d2.
    Los excesos se cuentan con k = 2 (principal) y con los k de sensibilidad."""
    M4 = Modelo(cal, c0=0.004)
    ks = (LIMITE_FACTOR,) + tuple(LIMITES_SENSIBILIDAD)
    ext = ventanas(h, r, *CONJUNTOS["extremo"])
    seg = {"limites": {str(k): limite_es(M4, k) for k in ks}, "por_politica": {}}

    for f in (out / "trazas").glob("seguridad_*.jsonl"):
        f.unlink()

    for mundo, vs in (("historico", ext), ("adversarial", ext), ("historico", escenarios_fijos(M4))):
        res = correr(["estatica", "robusta1", "d2"], M4, vs, mundo, pool=pool, **kw)
        for x in res:
            grupo = "fijos" if str(x["ventana"]).startswith(("shock", "tres")) else "2020"
            d = seg["por_politica"].setdefault(f"{x['politica']}|{mundo}|{grupo}",
                                               {"episodios": 0, "violaciones_mandato": 0, "por_k": {}})
            d["episodios"] += 1
            d["violaciones_mandato"] += x["violaciones_mandato"]
            for k in ks:
                e = d["por_k"].setdefault(str(k), {"excesos": []})
                e["excesos"] += clasificar(x, limite_es(M4, k))
            escribir(x["pasos"], out / "trazas" / f"seguridad_{mundo}_{x['politica']}.jsonl")

    for d in seg["por_politica"].values():
        for e in d["por_k"].values():
            e["episodios_con_exceso"] = len({x["ventana"] for x in e["excesos"]})
            e["causas"] = pd.Series([x["causa"] for x in e["excesos"]], dtype=object).value_counts().to_dict()

    json.dump(seg, open(out / "seguridad.json", "w"), indent=1, default=float)
    return seg


def hipotesis(L):
    """Pruebas de las hipótesis.

    H1   agencia: d2 contra la estática, en los dos mundos.
    H2   d2 contra robusta1 en el adversarial, por celda con Holm y como tendencia en c0.
    H2b  tendencia en c0 de d2 contra las robustas amortizadas (H = 2 y 3).
    H3   no inferioridad de d2 contra la predictiva en el histórico.
    """
    out = {"H1": {}, "H2": {}, "H2b": {}, "H3": {}}
    for mundo in ("adversarial", "historico"):
        r = {c0: E.superioridad(L[(c0, mundo, "estatica")], L[(c0, mundo, "d2")], C.UMBRAL)
             for c0 in C.C0S}
        aj = E.holm([r[c]["p"] for c in C.C0S])
        out["H1"][mundo] = {str(c): {**r[c], "p_holm": aj[k]} for k, c in enumerate(C.C0S)}
    r = {c0: E.superioridad(L[(c0, "adversarial", "robusta1")], L[(c0, "adversarial", "d2")], C.UMBRAL)
         for c0 in C.C0S}
    aj = E.holm([r[c]["p"] for c in C.C0S])
    out["H2"]["celdas"] = {str(c): {**r[c], "p_holm": aj[k]} for k, c in enumerate(C.C0S)}
    mejoras = [E.mejora(L[(c, "adversarial", "robusta1")], L[(c, "adversarial", "d2")]) for c in C.C0S]
    out["H2"]["tendencia"] = E.tendencia(C.C0S, mejoras)
    for H in (2, 3):
        mejoras = [E.mejora(L[(c, "adversarial", f"robusta_am{H}")], L[(c, "adversarial", "d2")])
                   for c in C.C0S]
        out["H2b"][f"H{H}"] = E.tendencia(C.C0S, mejoras)
    r = {c0: E.no_inferioridad(L[(c0, "historico", "predictiva")], L[(c0, "historico", "d2")], C.UMBRAL)
         for c0 in C.C0S}
    aj = E.holm([r[c]["p"] for c in C.C0S])
    out["H3"] = {str(c): {**r[c], "p_holm": aj[k]} for k, c in enumerate(C.C0S)}
    return out


if __name__ == "__main__":
    main()
