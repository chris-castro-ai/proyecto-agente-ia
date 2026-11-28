"""Datos: descarga de precios OHLC diarios, volatilidad de Parkinson y ventanas de episodios.

El agente percibe la log-volatilidad h_t. Para cada mercado y día,
    σ²_P = ln(High/Low)² / (4 ln 2)      (Parkinson, 1980)
y h_t = ½ ln(media de σ²_P en los últimos SUAVIZADO días). El promedio usa solo el día t y los
anteriores.

AIMA §2.3: los sensores. El agente percibe la volatilidad al cierre; el presupuesto del
adversario y su próxima jugada no se observan.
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


def agregar_ipsa(origen=RAIZ / "datos" / "ipsa_investing.csv", destino=CSV):
    """Agrega al CSV largo el IPSA exportado a mano desde Investing.com (mercado "IPSA").

    El archivo de Investing trae fechas DD-MM-YYYY y números con coma de miles. La columna de
    volumen viene vacía y se descarta. El cierre está en la columna "Price".
    """
    x = pd.read_csv(origen, encoding="utf-8-sig")
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
    x = pd.DataFrame({"Date": pd.to_datetime(x["Date"], format="%d-%m-%Y"),
                      "Open": num(x["Open"]), "High": num(x["High"]), "Low": num(x["Low"]),
                      "Close": num(x["Price"]), "mercado": "IPSA"}).dropna().sort_values("Date")
    d = pd.read_csv(destino, parse_dates=["Date"])
    d = pd.concat([d[d.mercado != "IPSA"], x])
    d.to_csv(destino, index=False)
    return x


def parkinson(high, low):
    """Desviación de Parkinson de un día."""
    return np.sqrt(np.log(high / low) ** 2 / (4 * np.log(2)))


def filtro_calidad(d, factor=6.0, plano=0.5, ventana=60):
    """Marca los días OHLC inconsistentes o con una mecha aislada (un solo extremo disparado).

    Regla 1: Low ≤ Close ≤ High. La apertura queda fuera de esta regla porque en el IPSA, hasta
    2013, la "apertura" publicada es el cierre del día anterior.
    Regla 2: sea m la mediana de ln(High/Low) en los `ventana` días previos del mismo mercado. Un
    día se descarta si su mecha mayor (ln(High/max(O,C)) o ln(min(O,C)/Low)) supera factor·m, su
    mecha menor queda bajo plano·m y la mecha mayor supera el movimiento de cierre a cierre. En un
    día de crisis real el rango se abre hacia los dos lados o el cierre lo acompaña (Nikkei,
    15-mar-2011).
    Devuelve una serie booleana con True en los días válidos. Cada mercado se revisa por separado.
    """
    ok1 = (d.Low <= d.Close * (1 + 1e-6)) & (d.High >= d.Close * (1 - 1e-6))
    hl = np.log(d.High / d.Low)
    m = hl.groupby(d.mercado).transform(lambda s: s.shift(1).rolling(ventana, min_periods=20).median())
    arriba = np.log(d.High / d[["Open", "Close"]].max(axis=1))
    abajo = np.log(d[["Open", "Close"]].min(axis=1) / d.Low)
    mayor, menor = np.maximum(arriba, abajo), np.minimum(arriba, abajo)
    rc = np.log(d.Close).groupby(d.mercado).diff().abs()
    mecha = (mayor > factor * m) & (menor < plano * m) & (mayor > rc)
    return ok1 & ~mecha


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
