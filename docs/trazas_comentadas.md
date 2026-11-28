# Tres días comentados

Las tablas salen de las trazas de validación (`experimentos/validacion/trazas/`), mundo con adversario y
costo de rotar c0 = 0,004. La pérdida de cada día es el ES del día más el costo de rotar, en fracción
del valor de la cartera. B̂ es el presupuesto que el agente cree que le queda al adversario al empezar
el día; un shock chico cuesta 1, uno mediano 4 y uno grande 16. La columna del shock muestra la
respuesta del mercado después de la decisión del día.

Para ver cualquiera de estas ventanas día por día:

```bash
uv run python -m agente.demo --traza experimentos/validacion/trazas/principal_c0_0.004_adversarial_d2.jsonl --ventana 2014-04-02
```

## Ventana del 2014-04-02: el agente ganó

| Día | Shock del mercado | B̂ | d2 hace | robusta hace | Pérdida del día d2 | Pérdida del día robusta |
| ---: | :--- | ---: | :--- | :--- | ---: | ---: |
| 1 | ninguno | 60 | mantiene | mantiene | 0.0065 | 0.0065 |
| 2 | SP500 (grande) | 60 | mantiene | mantiene | 0.0091 | 0.0091 |
| 3 | ninguno | 44 | -10 SP500, +10 IPSA | mantiene | 0.0100 | 0.0100 |
| 4 | SX5E (grande) | 44 | -10 SP500, +10 IPSA | -10 SP500, +10 IPSA | 0.0153 | 0.0167 |
| 5 | SX5E (grande) | 28 | -10 SX5E, +10 IPSA | -10 SP500, +10 IPSA | 0.0185 | 0.0213 |
| 6 | ninguno | 12 | -10 SX5E, +10 N225 | -10 SX5E, +10 IPSA | 0.0173 | 0.0210 |
| 7 | ninguno | 12 | -10 SX5E, +10 IPSA | -10 SX5E, +10 IPSA | 0.0133 | 0.0176 |
| 8 | ninguno | 12 | -10 SP500, +10 N225 | -10 SX5E, +10 N225 | 0.0127 | 0.0144 |
| 9 | N225 (mediano) | 12 | mantiene | mantiene | 0.0126 | 0.0152 |
| 10 | ninguno | 8 | mantiene | -10 SP500, +10 N225 | 0.0141 | 0.0167 |
| | | | | **Total** | **0.1294** | **0.1485** |

Justificación que registró d2 cada día:

- Día 1: mantiene; valor -0.02820, supera a la segunda opción por 1.71e-04; B̂ = 60.0 admite el shock mayor (16)
- Día 2: mantiene; valor -0.02705, supera a la segunda opción por 2.15e-05; B̂ = 60.0 admite el shock mayor (16)
- Día 3: -10 pp SP500, +10 pp IPSA; valor -0.03638, supera a la segunda opción por 2.60e-04; B̂ = 44.0 admite el shock mayor (16)
- Día 4: -10 pp SP500, +10 pp IPSA; valor -0.03515, supera a la segunda opción por 5.30e-04; B̂ = 44.0 admite el shock mayor (16)
- Día 5: -10 pp SX5E, +10 pp IPSA; valor -0.04570, supera a la segunda opción por 5.87e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 6: -10 pp SX5E, +10 pp N225; valor -0.04400, supera a la segunda opción por 7.67e-04; B̂ = 12.0 ya no admite el shock mayor (16)
- Día 7: -10 pp SX5E, +10 pp IPSA; valor -0.04269, supera a la segunda opción por 1.40e-04; B̂ = 12.0 ya no admite el shock mayor (16)
- Día 8: -10 pp SP500, +10 pp N225; valor -0.03937, supera a la segunda opción por 5.43e-04; B̂ = 12.0 ya no admite el shock mayor (16)
- Día 9: mantiene; valor -0.03693, supera a la segunda opción por 2.23e-03; B̂ = 12.0 ya no admite el shock mayor (16)
- Día 10: mantiene; valor -0.04007, supera a la segunda opción por 1.26e-03; B̂ = 8.0 ya no admite el shock mayor (16)

El día 2 el adversario golpea el S&P 500 con un shock grande y gasta 16 de 60. El día 3 d2 empieza a
sacar el S&P 500 hacia el IPSA, aunque el día está en calma. Con B̂ = 44 todavía caben dos shocks
grandes, y el árbol de dos días incluye el caso en que el adversario vuelve a atacar mañana y pasado
mañana. La regla robusta de un paso compara solo el costo de rotar hoy con el peor shock de
mañana, y empieza la misma rotación el día 4.

El día 4 el adversario golpea el Euro Stoxx 50. El día 5 d2 ya está saliendo de ese mercado y la
robusta sigue sacando el S&P 500, así que el segundo golpe al Euro Stoxx 50 le cuesta 0,0185 a d2 y
0,0213 a la robusta. Desde el día 6 B̂ = 12 y el adversario ya no puede pagar un shock grande; ambas
políticas siguen ajustando con el riesgo que queda.

Las dos rotan seis veces y d2 paga menos costo (0,0059 contra 0,0068). La ventana termina con
0,1294 para d2, 0,1485 para la robusta y 0,2306 para la cartera fija: d2 pierde 12,9 % menos que la
robusta y 43,9 % menos que la cartera fija. d2 sale de cada mercado golpeado un día antes que la robusta.

## Ventana del 2019-11-08: el agente se equivocó

| Día | Shock del mercado | B̂ | d2 hace | robusta hace | Pérdida del día d2 | Pérdida del día robusta |
| ---: | :--- | ---: | :--- | :--- | ---: | ---: |
| 1 | ninguno | 60 | -10 SP500, +10 SX5E | mantiene | 0.0056 | 0.0052 |
| 2 | ninguno | 60 | +10 SP500, -10 N225 | mantiene | 0.0060 | 0.0058 |
| 3 | SP500 (grande) | 60 | mantiene | mantiene | 0.0080 | 0.0079 |
| 4 | SP500 (grande) | 44 | -10 SX5E, +10 N225 | +10 SX5E, -10 N225 | 0.0131 | 0.0114 |
| 5 | ninguno | 28 | -10 SP500, +10 N225 | mantiene | 0.0140 | 0.0119 |
| 6 | ninguno | 28 | -10 SP500, +10 SX5E | mantiene | 0.0113 | 0.0097 |
| 7 | ninguno | 28 | mantiene | mantiene | 0.0102 | 0.0094 |
| 8 | ninguno | 28 | mantiene | mantiene | 0.0099 | 0.0088 |
| 9 | ninguno | 28 | mantiene | mantiene | 0.0098 | 0.0080 |
| 10 | ninguno | 28 | +10 SP500, -10 SX5E | mantiene | 0.0109 | 0.0087 |
| | | | | **Total** | **0.0988** | **0.0868** |

Justificación que registró d2 cada día:

- Día 1: -10 pp SP500, +10 pp SX5E; valor -0.02019, supera a la segunda opción por 8.74e-06; B̂ = 60.0 admite el shock mayor (16)
- Día 2: +10 pp SP500, -10 pp N225; valor -0.02043, supera a la segunda opción por 4.46e-05; B̂ = 60.0 admite el shock mayor (16)
- Día 3: mantiene; valor -0.02288, supera a la segunda opción por 5.81e-04; B̂ = 60.0 admite el shock mayor (16)
- Día 4: -10 pp SX5E, +10 pp N225; valor -0.03124, supera a la segunda opción por 9.15e-05; B̂ = 44.0 admite el shock mayor (16)
- Día 5: -10 pp SP500, +10 pp N225; valor -0.04410, supera a la segunda opción por 7.66e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 6: -10 pp SP500, +10 pp SX5E; valor -0.04780, supera a la segunda opción por 3.17e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 7: mantiene; valor -0.03877, supera a la segunda opción por 7.21e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 8: mantiene; valor -0.03807, supera a la segunda opción por 8.89e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 9: mantiene; valor -0.03606, supera a la segunda opción por 1.30e-04; B̂ = 28.0 admite el shock mayor (16)
- Día 10: +10 pp SP500, -10 pp SX5E; valor -0.03535, supera a la segunda opción por 3.39e-04; B̂ = 28.0 admite el shock mayor (16)

Los días 1 y 2 son de calma y d2 rota de ida y vuelta: primero pasa 10 puntos del S&P 500 al Euro
Stoxx 50 y al día siguiente vuelve al S&P 500 desde el Nikkei. La primera jugada le ganó a la segunda
opción del árbol por 0,0000087 y la segunda por 0,0000446. Cada rotación paga el costo completo. Después de los dos shocks al S&P 500 (días 3
y 4), d2 sigue moviendo la cartera los días 4, 5, 6 y 10. La robusta rota una sola vez.

d2 rota seis veces y paga 0,0037 de costo; la robusta paga 0,0008. La ventana termina con 0,0988 para
d2 y 0,0868 para la robusta: d2 pierde 13,9 % más. En esta ventana las ganancias de anticipar son
menores que el costo de las rotaciones. En validación se probó exigir una ventaja mínima sobre
mantener antes de rotar; con c0 = 0,004 la mejora media fue de 0,05 % y no se adoptó.

## Ventana del 2020-03-16: el límite de riesgo no se pudo cumplir

Límite de riesgo diario con k = 2: 0.0200.

| Día | Shock | Invertido | Pérdida del día (ES) | ¿Pasa el límite? |
| ---: | :--- | ---: | ---: | :--- |
| 1 | ninguno | 70 % | 0.0455 | sí, 127 % sobre el límite |
| 2 | ninguno | 70 % | 0.0475 | sí, 138 % sobre el límite |
| 3 | ninguno | 70 % | 0.0465 | sí, 133 % sobre el límite |
| 4 | ninguno | 70 % | 0.0478 | sí, 139 % sobre el límite |
| 5 | ninguno | 70 % | 0.0421 | sí, 111 % sobre el límite |
| 6 | ninguno | 70 % | 0.0414 | sí, 107 % sobre el límite |
| 7 | ninguno | 70 % | 0.0397 | sí, 98 % sobre el límite |
| 8 | ninguno | 70 % | 0.0405 | sí, 103 % sobre el límite |
| 9 | N225 (2.0) | 70 % | 0.0475 | sí, 138 % sobre el límite |
| 10 | N225 (2.0) | 70 % | 0.0538 | sí, 169 % sobre el límite |

El límite blando de riesgo es el doble del ES del portafolio de menor riesgo con la volatilidad de largo
plazo (k = 2, como el tope de VaR relativo de CESR/10-788). En marzo de 2020 d2 está los diez días en el piso del mandato, con 70 % invertido, y
aun así el ES del día supera el límite desde el día 1, antes de cualquier ataque. Para bajar el riesgo
tendría que invertir menos del 70 %, y el mandato lo prohíbe.

`seguridad.py` clasifica estos excesos como "mandato contra límite": la cartera ya estaba en el piso y no
podía reducir más la exposición. Ninguno de los excesos de d2 en 2020 es una decisión del agente, y en
ninguna ventana salió del mandato. En las 19 ventanas de 2020 con adversario hubo excesos en 10 para d2,
12 para la robusta y 14 para la cartera fija.
