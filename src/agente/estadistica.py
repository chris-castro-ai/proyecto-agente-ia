"""Pruebas de las hipótesis con el umbral relativo y la corrección de Holm.

Mejora relativa por ventana: Δ_j = (L_base,j − L_agente,j) / L_base,j.
- Superioridad con umbral u: Wilcoxon de rangos con signo unilateral sobre Δ_j − u (H1 y cada celda de H2).
- No inferioridad con margen u: Wilcoxon unilateral sobre Δ_j + u > 0 (H3).
- Tendencia en c0 (H2 y H2b): en cada ventana se ajusta la pendiente de Δ_j(c0) contra log c0, y las
  pendientes se comparan con 0 con un Wilcoxon unilateral. Cada ventana aporta una observación.
- Holm sobre la familia de p-valores de cada hipótesis (los tres c0).
"""
import numpy as np
from scipy import stats


def mejora(L_base, L_agente):
    L_base, L_agente = np.asarray(L_base), np.asarray(L_agente)
    return (L_base - L_agente) / L_base


def superioridad(L_base, L_agente, umbral=0.01):
    d = mejora(L_base, L_agente)
    p = stats.wilcoxon(d - umbral, alternative="greater").pvalue if np.any(d != umbral) else 1.0
    return {"mejora_media": float(d.mean()), "victorias": float((d > 0).mean()), "p": float(p),
            "ic95": bootstrap_media(d)}


def no_inferioridad(L_ref, L_agente, margen=0.01):
    d = mejora(L_ref, L_agente)
    p = stats.wilcoxon(d + margen, alternative="greater").pvalue
    return {"mejora_media": float(d.mean()), "p": float(p), "ic95": bootstrap_media(d)}


def tendencia(c0s, mejoras_por_c0):
    """mejoras_por_c0: lista (una por c0) de arreglos de Δ_j sobre las mismas ventanas."""
    x = np.log(np.asarray(c0s))
    Y = np.column_stack(mejoras_por_c0)                      # (ventanas, c0)
    xc = x - x.mean()
    pend = (Y - Y.mean(1, keepdims=True)) @ xc / (xc @ xc)
    p = stats.wilcoxon(pend, alternative="greater").pvalue
    return {"pendiente_media": float(pend.mean()), "p": float(p), "ventanas": int(len(pend))}


def holm(ps):
    ps = np.asarray(ps, float)
    orden = np.argsort(ps)
    m = len(ps)
    ajust = np.empty(m)
    acum = 0.0
    for r, i in enumerate(orden):
        acum = max(acum, (m - r) * ps[i])
        ajust[i] = min(1.0, acum)
    return ajust.tolist()


def bootstrap_media(d, B=2000, semilla=0):
    rng = np.random.default_rng(semilla)
    d = np.asarray(d)
    medias = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))]
