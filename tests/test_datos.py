"""Pruebas de la carga de datos y las ventanas."""
import numpy as np
import pandas as pd
import pytest

from agente import config as C
from agente.datos import CSV, cargar, parkinson, ventanas


# ---------- datos ----------
def test_parkinson_valor_conocido():
    # High/Low = e^0,02 → σ = 0,02 / sqrt(4 ln 2)
    assert parkinson(np.exp(0.02), 1.0) == pytest.approx(0.02 / np.sqrt(4 * np.log(2)))


def test_suavizado_no_mira_el_futuro():
    """Cambiar el último día del CSV no puede alterar h en los días anteriores."""
    d = pd.read_csv(CSV, parse_dates=["Date"])
    h1, _ = cargar(CSV, hasta="2008-03-01", filtrar=False)
    ult = d.Date[d.Date < "2008-03-01"].max()
    d2 = d.copy()
    d2.loc[d2.Date == ult, "High"] *= 1.5
    tmp = CSV.parent / "_tmp_prueba.csv"
    d2.to_csv(tmp, index=False)
    h2, _ = cargar(tmp, hasta="2008-03-01", filtrar=False)
    tmp.unlink()
    assert np.allclose(h1.iloc[:-1], h2.iloc[:-1])
    assert not np.allclose(h1.iloc[-1], h2.iloc[-1])


def test_filtro_saca_errores_y_conserva_crisis():
    """Saca las mechas aisladas del IPSA y conserva días de crisis reales."""
    from agente.datos import filtro_calidad
    d = pd.read_csv(CSV, parse_dates=["Date"])
    d = d[(d.High > d.Low) & (d.Low > 0)].sort_values(["mercado", "Date"])
    malo = d[~filtro_calidad(d)]
    claves = set(zip(malo.mercado, malo.Date.dt.strftime("%Y-%m-%d")))
    if "IPSA" in set(d.mercado):
        assert ("IPSA", "2013-09-25") in claves
    for real in [("N225", "2011-03-15"), ("SP500", "2020-03-16"), ("SP500", "2020-03-19")]:
        assert real not in claves
    assert len(malo) < 0.001 * len(d)


def test_ventanas_no_se_solapan():
    h, r = cargar()
    v = ventanas(h, r, C.FIN_VAL, C.FIN_EXTREMO)
    fechas = [pd.Timestamp(x[0]) for x in v]
    pos = [h.index.get_loc(f) for f in fechas]
    assert all(b - a == C.T + 1 for a, b in zip(pos, pos[1:]))
    assert all(len(x[2]) == C.T for x in v)
