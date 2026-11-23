"""Trazas por paso en JSONL: lo percibido, el estado interno, la decisión y su justificación.

Una línea por día y por episodio. La justificación se arma con los valores del árbol: qué acción
ganó, por cuánto supera a la segunda opción y si B̂ todavía admite el shock mayor.
"""
import json

import numpy as np

from . import config as C


def _l(x, nd=5):
    return np.round(np.asarray(x, dtype=float), nd).tolist()


def justificar(w_prev, w_dec, info, b_hat, M):
    top = info["mejores_3"]
    cambio = np.round(np.asarray(w_dec) - np.asarray(w_prev), 2)
    mov = "mantiene" if not np.any(cambio) else ", ".join(
        f"{'+' if c > 0 else ''}{int(round(100 * c))} pp {C.MERCADOS[i]}" for i, c in enumerate(cambio) if c)
    margen = top[0]["valor"] - top[1]["valor"] if len(top) > 1 else float("nan")
    mayor = max(c for _, c in M.shocks.values())
    return (f"{mov}; valor {top[0]['valor']:.5f}, supera a la segunda opción por {margen:.2e}; "
            f"B̂ = {b_hat:.1f} {'admite' if b_hat >= mayor else 'ya no admite'} el shock mayor ({mayor:.0f})")


def paso(ventana, t, mundo, politica, s, w_dec, info, M, h_real, gasto, costo, perdida, shock=None):
    d = {"ventana": ventana, "t": t, "mundo": mundo, "politica": politica,
         "percibido": {"vol": _l(np.exp(s.h)), "sorpresa": _l(s.sorpresa) if len(s.sorpresa) else None},
         "estado": {"w": _l(s.w, 2), "b_hat": round(float(s.b_hat), 3), "p_hat": round(float(s.p_hat), 3),
                    "pronostico_vol": _l(np.exp(M.pron(s.h)))},
         "decision": {"w": _l(w_dec, 2)},
         "resultado": {"vol_realizada": _l(np.exp(h_real)), "shock": shock, "gasto": round(float(gasto), 3),
                       "costo": round(float(costo), 7), "es": round(float(perdida), 7)}}
    if info is not None:
        d["decision"].update({"valor_raiz": info["valor_raiz"], "mejores_3": info["mejores_3"],
                              "n_acciones": info["n_acciones"], "segundos": round(info["segundos"], 4),
                              "justificacion": justificar(s.w, w_dec, info, s.b_hat, M)})
    return d


def escribir(pasos, ruta):
    with open(ruta, "a") as f:
        for p in pasos:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
