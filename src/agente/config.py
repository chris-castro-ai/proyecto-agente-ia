"""Parámetros del experimento.

Cada número que cambia los resultados está definido en este archivo.

AIMA §2.3 (pp. 42-47): fija la medida de desempeño (P de PEAS) y los límites de los actuadores.
"""
from scipy import stats

# Mercados. El quinto se elige con SEGUNDO_LATAM: "IPSA" (exportado a mano desde Investing.com),
# "CHILE" (ETF ECH en dólares, Yahoo) o "MEXICO" (^MXX, Yahoo).
SEGUNDO_LATAM = "IPSA"
TICKERS = {"SP500": "^GSPC", "SX5E": "^STOXX50E", "N225": "^N225", "BVSP": "^BVSP",
           "CHILE": "ECH", "MEXICO": "^MXX"}
MERCADOS = ["SP500", "SX5E", "N225", "BVSP", SEGUNDO_LATAM]
N = len(MERCADOS)

# Períodos: desarrollo 2007-2013, validación 2014-2019, escenarios extremos 2020 y prueba 2021-2025.
# La prueba se corrió una sola vez, con el diseño ya fijo.
INICIO = "2007-11-20"            # primer día con datos de todos los mercados (Euro Stoxx 50 y ECH)
FIN_DEV = "2014-01-01"           # la calibración usa 2007-11-20 a 2013-12-31
FIN_VAL = "2020-01-01"           # validación 2014-2019
FIN_EXTREMO = "2021-01-01"       # 2020, escenarios extremos (límites de seguridad)
FIN_PRUEBA = "2026-01-01"        # prueba 2021-2025

# Episodios y percepción
T = 10                           # días por episodio
SUAVIZADO = 5                    # días que promedia la varianza de Parkinson antes del logaritmo

# Mandato y tamaño de las acciones: se mueve de a 10 %, máximo 40 % por mercado,
# inversión total entre 70 y 90 %
PASO = 0.10
TOPE = 0.40
PISO = 0.70
TECHO = 0.90

# Adversario: shocks de 0,5Δ, Δ y 2Δ en la dirección más plausible, con Δ = K_DELTA desviaciones
# estándar del residuo del VAR
NIVELES = (0.5, 1.0, 2.0)
K_DELTA = 2.0
P_ADV = 0.3                      # probabilidad de ataque que el agente supone al planificar

# Pérdida diaria: ES al 97,5 % bajo normalidad, K_ES = φ(z) / (1 − 0,975)
ALFA_ES = 0.975
K_ES = float(stats.norm.pdf(stats.norm.ppf(ALFA_ES)) / (1 - ALFA_ES))

# Costo de rotación c_i(h) = c0 · exp(γ (h_i − μ_i)). Se prueban tres valores de c0
C0S = (0.002, 0.004, 0.008)
C0_CONFIRMATORIO = 0.004         # el recocido simulado solo se corre con este c0
GAMMA = 1.0

# Mejora mínima que piden las hipótesis, medida como (L_base − L_agente) / L_base
UMBRAL = 0.01
