"""Datos: descarga de precios OHLC diarios, volatilidad de Parkinson y ventanas de episodios.

El agente percibe la log-volatilidad h_t. Para cada mercado y día,
    σ²_P = ln(High/Low)² / (4 ln 2)      (Parkinson, 1980)
y h_t = ½ ln(media de σ²_P en los últimos SUAVIZADO días). El promedio usa solo el día t y los
anteriores.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

RAIZ = Path(__file__).resolve().parents[2]
CSV = RAIZ / "datos" / "ohlc.csv"


def descargar(destino=CSV, hasta=C.FIN_PRUEBA):
    """Baja de Yahoo los seis tickers de config.TICKERS y guarda un CSV largo (Date, OHLC, mercado)."""
    import yfinance as yf
    tick = {v: k for k, v in C.TICKERS.items()}
    d = yf.download(list(tick), start="2007-01-01", end=hasta, auto_adjust=False,
                    progress=False, group_by="ticker")
    filas = []
    for t, nom in tick.items():
        x = d[t][["Open", "High", "Low", "Close"]].dropna().copy()
        x["mercado"] = nom
        filas.append(x.reset_index())

    out = pd.concat(filas)
    Path(destino).parent.mkdir(exist_ok=True)
    out.to_csv(destino, index=False)
    return out


def parkinson(high, low):
    """Desviación de Parkinson de un día."""
    return np.sqrt(np.log(high / low) ** 2 / (4 * np.log(2)))


def cargar(csv=CSV, mercados=None, suavizado=C.SUAVIZADO, desde=C.INICIO, hasta=None, filtrar=True):
    """Devuelve (h, r): log-volatilidad suavizada y log-retorno de cierre, días comunes a los mercados."""
    mercados = mercados or C.MERCADOS
    d = pd.read_csv(csv, parse_dates=["Date"])
    d = d[d.mercado.isin(mercados) & (d.High > d.Low) & (d.Low > 0)]
    d = d.sort_values(["mercado", "Date"]).copy()
    if filtrar:
        d = d[filtro_calidad(d)]

    d["park"] = parkinson(d.High, d.Low)
    h = d.pivot(index="Date", columns="mercado", values="park")[mercados]
    c = d.pivot(index="Date", columns="mercado", values="Close")[mercados]
    ok = h.notna().all(axis=1) & c.notna().all(axis=1)
    v, c = h[ok] ** 2, c[ok]

    if suavizado > 1:
        h = np.log(np.sqrt(v.rolling(suavizado).mean())).dropna()
    else:
        h = np.log(np.sqrt(v))

    r = np.log(c.loc[h.index]).diff()
    h, r = h.iloc[1:], r.iloc[1:]
    sel = (h.index >= desde) & ((h.index < hasta) if hasta else True)
    return h[sel], r[sel]


def ventanas(h, r, desde, hasta, T=C.T):
    """Ventanas de T + 1 días sin días compartidos: el estado inicial y los T días siguientes.

    Cada ventana es (fecha, h0, h_futuro[T], r_futuro[T]).
    """
    idx = np.where((h.index >= desde) & (h.index < hasta))[0]
    H, R = h.to_numpy(), r.to_numpy()
    out = []
    for k in range(idx[0], idx[-1] - T, T + 1):
        if k + T < len(H):
            out.append((h.index[k].strftime("%Y-%m-%d"), H[k],
                        H[k + 1:k + 1 + T], R[k + 1:k + 1 + T]))
    return out
