<div align="center">

# Agente de cartera con búsqueda adversarial

**Un gestor de cartera que delibera con expectiminimax frente a un mercado que elige el peor shock plausible**

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-2B6CB0)
![uv](https://img.shields.io/badge/entorno-uv-2A9D8F)
![pytest](https://img.shields.io/badge/pruebas-57%20pasan-2A9D8F)
![AIMA](https://img.shields.io/badge/marco-AIMA%204.%C2%AA%20ed.%2C%20cap.%202%20y%205-B8860B)

Proyecto de la asignatura Inteligencia Artificial · Doctorado en Inteligencia Artificial, 2026<br>
Christopher Castro-Araya · ccastro@doctoradoia.cl

</div>

<p align="center"><img src="docs/img/arbol.png" width="860" alt="Árbol expectiminimax por niveles: gestor hoy, mercado, azar, gestor mañana, mercado y hoja"></p>

El agente reparte una cartera entre cinco índices accionarios (S&P 500, Euro Stoxx 50, Nikkei 225, Bovespa e
IPSA) durante una ventana de 10 días hábiles. Cada día percibe la volatilidad de los cinco mercados, actualiza
lo que cree sobre el presupuesto que le queda al adversario y decide si mantiene la cartera o mueve 10 puntos
porcentuales. Para decidir arma un árbol expectiminimax de dos decisiones (AIMA, §5.5). En cada nivel del
mercado, este puede quedarse en calma o aplicar un alza de volatilidad: elige el mercado y el tamaño que más
dañan a la cartera, mientras le alcance el presupuesto B.

**Contenido** · [Cómo funciona](#cómo-funciona) · [Resultados](#resultados-del-examen-2021-2025) ·
[Instalación](#instalación) · [Datos](#datos) · [Comando único](#comando-único) · [Demo](#demo) ·
[Trazas](#trazas) · [Módulos](#módulos) · [Cómo citar](#cómo-citar)

## Cómo funciona

<p align="center"><img src="docs/img/ciclo.png" width="760" alt="Ciclo del agente: percibe, actualiza la creencia, busca y actúa"></p>

| PEAS (AIMA §2.3) | En este agente |
| :--- | :--- |
| Medida de rendimiento | U = −L, con L = Σ de 10 días del ES diario al 97,5 % más el costo de rotar |
| Entorno | cinco índices; log-volatilidad con VAR(1) y contagio; mercado adversario con presupuesto B = 59,97 |
| Actuadores | mantener, ±10 puntos en una bolsa o pasar 10 de una a otra; el escudo deja 12 a 31 jugadas legales |
| Sensores | volatilidad de Parkinson al cierre; gasto del adversario (o la sorpresa al alza, si lo infiere) |

El mandato es una restricción dura: entre 70 y 90 % invertido y a lo más 40 % en cada mercado. El agente
es basado en modelo y en utilidad (AIMA §2.4): guarda la volatilidad, la cartera y su creencia B̂ sobre el
presupuesto del adversario, y elige la jugada de mayor utilidad esperada. d2 decide hoy y mañana antes de la
hoja; d1 decide solo hoy y sirve de ablación.

## Instalación

Requiere Python 3.12 o superior (probado con 3.13.13 en un Apple M5 con macOS 26.6) y [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest -q          # 57 pruebas; piden los CSV de datos/
```

## Datos

Los precios no se redistribuyen por los términos de uso de las fuentes; se entregan a la evaluación
por canal privado y su integridad se verifica con SHA-256:

```bash
shasum -a 256 -c datos/huellas.txt
```

Para conseguirlos desde cero:

1. Yahoo Finance (S&P 500, Euro Stoxx 50, Nikkei 225, Bovespa y el ETF ECH):

   ```bash
   uv run python -c "from agente.datos import descargar; descargar()"
   ```

   Escribe `datos/ohlc.csv`. Una descarga nueva puede diferir de la entregada en algún día corregido
   por Yahoo; en ese caso las huellas no calzan.
2. IPSA: exportar a mano el histórico diario desde Investing.com (2007-11 a 2025-12) como
   `datos/ipsa_investing.csv` y agregarlo:

   ```bash
   uv run python -c "from agente.datos import agregar_ipsa; agregar_ipsa()"
   ```

`datos.cargar()` aplica el filtro de días con errores (cierre fuera del rango del día y mechas
aisladas), que saca cuatro días del panel completo.

| Conjunto | Período | Uso |
| :--- | :--- | :--- |
| Desarrollo | 2007-11-20 a 2013-12-31 | calibración del VAR(1), de B y del costo de rotar |
| Validación | 2014 a 2019 | elegir el diseño (117 ventanas) |
| Extremo | 2020 | límites de seguridad (19 ventanas) |
| Prueba | 2021 a 2025 | examen, corrido una sola vez (98 ventanas) |

## Comando único

```bash
uv run python -m agente.reproducir                                  # validación 2014-2019, unos 40 min
uv run python -m agente.reproducir --conjunto prueba --abrir-prueba # examen 2021-2025
```

Cada corrida escribe en `experimentos/<conjunto>/` la tabla principal, la tabla por ventana, las
pruebas de hipótesis (`hipotesis.json`), la grilla de desajuste, los límites de seguridad y las
trazas. La semilla de cada ventana es 1000 más su índice (`evaluar.correr`) y es la misma para todas
las políticas, así que dos corridas dan los mismos números. El protocolo con las hipótesis y las pruebas
está en [`docs/protocolo.md`](docs/protocolo.md).

## Resultados del examen 2021-2025

Mejora de d2 por ventana, en porcentaje de la pérdida de la otra política (positivo: d2 pierde menos).
Estimador de Hodges-Lehmann con intervalo de 95 % por bootstrap de bloques de 6 ventanas; 98
ventanas. Las pruebas son de Wilcoxon unilateral con umbral de 1 % y corrección de Holm sobre los
tres costos.

| Hipótesis | Comparación | c0 = 0,002 | c0 = 0,004 | c0 = 0,008 |
| :--- | :--- | ---: | ---: | ---: |
| H1, con adversario | contra la cartera fija | +20,3 [17,0; 23,6] | +18,3 [15,0; 22,0] | +15,6 [12,1; 18,9] |
| H1, histórico | contra la cartera fija | +2,3 [1,1; 3,2] | +1,2 [0,3; 2,1] | +0,0 [−0,7; 0,7] |
| H2, con adversario | contra la regla robusta de un paso | +1,2 [0,6; 1,8] | +1,6 [0,8; 2,4] | +4,6 [3,9; 5,5] |
| H3, histórico | contra la predictiva (no inferioridad, −1 %) | −0,7 [−1,1; −0,2] | −0,1 [−0,7; 0,2] | −0,0 [−0,7; 0,6] |

H1 pasa con adversario en los tres costos y en el histórico solo con c0 = 0,002. La ventaja sobre
la regla robusta crece con el costo de rotar (pendiente con p = 2·10⁻⁷). H3 pasa en los tres
costos por Wilcoxon; con c0 = 0,002 el intervalo llega a −1,1 %. Contra d1 y contra las robustas
que reparten el costo en 2 y 3 días, d2 queda a menos de 1 % (H2b). En 2020 el agente nunca salió
del mandato. Las medias por celda están en `experimentos/prueba/hipotesis.json`.

La ventaja sobre la regla robusta se mantiene cuando el mundo se aparta de lo que supone el agente
(`experimentos/prueba/desajuste.csv`); solo se debilita con un adversario que guarda el presupuesto para el final.

<p align="center"><img src="docs/img/sensibilidad.png" width="760" alt="Sensibilidad de la ventaja de d2 sobre robusta1"></p>

## Carpetas

| Carpeta | Contenido |
| :--- | :--- |
| `src/agente/` | el código (ver el diagrama) |
| `tests/` | pruebas con pytest |
| `datos/` | `huellas.txt`; los CSV se copian aquí y no se suben |
| `experimentos/validacion/` | resultados y trazas de 2014-2019 |
| `experimentos/prueba/` | resultados y trazas del examen 2021-2025 |
| `docs/` | protocolo de evaluación y tres días comentados |

## Módulos

```mermaid
flowchart LR
    config --> datos & calibracion & entorno & mundo & trazas
    calibracion --> entorno
    entorno --> agente & lineas_base & seguridad
    mundo --> lineas_base
    agente & entorno & lineas_base & mundo & trazas --> evaluar
    evaluar & estadistica & seguridad & datos & calibracion --> reproducir
    evaluar & datos & calibracion --> demo
    agente & datos & calibracion & entorno --> costo
```

`config` lo importan todos los módulos salvo `agente` y `estadistica`; el diagrama muestra solo sus
flechas hacia los módulos de base.

| Módulo | Qué hace | AIMA |
| :--- | :--- | :--- |
| `config.py` | mercados, fechas, mandato, niveles de shock, costos y semillas | |
| `datos.py` | descarga, volatilidad de Parkinson, filtro de errores, ventanas | |
| `calibracion.py` | VAR(1) de la log-volatilidad, covarianza de los residuos y presupuesto B | |
| `entorno.py` | modelo de transición, ES, costo de rotar, shocks del adversario, jugadas legales | §2.3, §5.5 |
| `agente.py` | estado interno con la creencia B̂ y búsqueda expectiminimax de 1 y 2 días | §2.4, §4.4, §5.5 |
| `mundo.py` | sorteos con semilla y adversario de evaluación | §2.3 |
| `lineas_base.py` | cartera fija, predictiva, robusta de H días y recocido simulado | §4.1 |
| `evaluar.py` | un episodio de 10 días y la corrida de todas las ventanas | §2.1 (medida de rendimiento) |
| `estadistica.py` | Wilcoxon, Holm, intervalos por bloques | |
| `seguridad.py` | límites de ES y clasificación de los excesos | |
| `trazas.py` | registro de percepción, estado, decisión y resultado de cada día | |
| `costo.py` | conteo de nodos y tiempo por decisión | §5.5 |
| `reproducir.py` | comando único | |
| `demo.py` | demo día por día y visor de trazas | |

## Trazas

Cada archivo de `experimentos/<conjunto>/trazas/` corresponde a un costo, un mundo y una política
(`principal_c0_0.008_adversarial_d2.jsonl`). Cada línea es un día de una ventana:

| Campo | Contenido |
| :--- | :--- |
| `ventana`, `t`, `mundo`, `politica` | qué ventana, qué día (0 a 9), qué mundo y qué política |
| `percibido.vol` | volatilidad diaria de los cinco mercados al cierre |
| `percibido.sorpresa` | diferencia en logaritmo entre la volatilidad observada y la pronosticada |
| `estado.w`, `estado.b_hat` | cartera con que llega al día y presupuesto que el agente cree que le queda al adversario |
| `decision.mejores_3` | las tres mejores jugadas del árbol con su valor (menos la pérdida esperada) |
| `decision.n_acciones`, `decision.segundos` | jugadas legales evaluadas y tiempo de la decisión |
| `decision.justificacion` | la decisión en una línea, con el margen sobre la segunda opción |
| `resultado` | volatilidad del día siguiente, shock del adversario y su gasto, costo y ES del día |

[`docs/trazas_comentadas.md`](docs/trazas_comentadas.md) comenta tres días: uno en que el agente
ganó, uno en que se equivocó y uno en que el límite de seguridad no se pudo cumplir.

## Demo

```bash
uv run python -m agente.demo --fecha 2022-03-04 --c0 0.008
```

Muestra el ciclo de cada día (percibe, cree, busca, actúa, responde el mundo, pérdida). Enter avanza un
día, `t` corre el resto y `q` sale. Al final compara la pérdida con la cartera fija y la regla robusta
con el mismo azar. Una ventana toma entre 8 y 10 segundos.

| Opción | Qué cambia |
| :--- | :--- |
| `--fecha` | inicio de la ventana (usa la más cercana con datos) |
| `--mundo adversarial` o `historico` | con adversario simulado o con la volatilidad real |
| `--profundidad 1` o `2` | días que mira el árbol |
| `--c0` | costo de rotar |
| `--p`, `--p-agente` | probabilidad de ataque del mundo y la que supone el agente |
| `--b` | presupuesto del adversario en veces B |
| `--tipo voraz` o `guarda` | adversario que gasta apenas puede o que guarda presupuesto |
| `--obs exacta` o `ruidosa` | si el agente ve el gasto del adversario o lo infiere de la sorpresa |
| `--semilla` | otro sorteo del mundo |
| `--cartera "SP500=40,SX5E=20,N225=10,BVSP=10"` | cartera inicial (tiene que cumplir el mandato) |
| `--piso`, `--techo`, `--tope`, `--paso` | reglas del mandato, solo durante la demo |
| `--todo` | corre los 10 días sin pausa |

Con `--traza` recorre una traza guardada sin calcular nada:

```bash
uv run python -m agente.demo --traza experimentos/prueba/trazas/principal_c0_0.008_adversarial_d2.jsonl --ventana 2022-03-04
```

## Cómo citar

```bibtex
@misc{castroaraya2026agente,
  author = {Castro-Araya, Christopher},
  title  = {Agente de cartera con búsqueda adversarial: expectiminimax frente a un mercado con presupuesto de shocks},
  year   = {2026},
  note   = {Proyecto del curso Inteligencia Artificial, Doctorado en Inteligencia Artificial},
  url    = {https://github.com/chris-castro-ai/proyecto-agente-ia}
}
```

Referencia del marco: S. Russell y P. Norvig, *Artificial Intelligence: A Modern Approach*, 4.ª ed., Pearson, 2021.
