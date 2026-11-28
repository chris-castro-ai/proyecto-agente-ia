# Protocolo de evaluación del agente (antes de abrir la prueba 2021-2025)

Este documento fija, antes de abrir el conjunto de prueba 2021-2025, todo lo que decide un
resultado: la medida de desempeño, los datos, las políticas, los mundos, las hipótesis con sus
pruebas y los límites de seguridad. Lo que cambie después del tag va a la tabla de desviaciones
(§9) con fecha y razón.

## 1. Medida de desempeño (congelada desde el avance)

Pérdida de un episodio de T = 10 días:

L = Σ_{t=1}^{10} [ ES₉₇,₅(w_t, h_{t+1}) + Σ_i c_i(h_t) |w_{t,i} − w_{t−1,i}| ],

con ES₉₇,₅(w, h) = K_ES · sqrt(xᵀ R x), x = w ⊙ exp(h), K_ES = φ(z₀,₉₇₅)/0,025, y
c_i(h) = c0 · exp(γ (h_i − μ_i)), γ = 1. El mandato (70 a 90 % invertido, máximo 40 % por mercado)
es una restricción dura.

## 2. Datos y calibración

- Mercados: S&P 500, Euro Stoxx 50, Nikkei 225, Bovespa e IPSA (Investing.com, exportado a mano el
  29-oct; los cuatro primeros desde Yahoo Finance).
- Volatilidad: Parkinson diaria, promediada en 5 días antes del logaritmo.
- Filtro de calidad (`datos.filtro_calidad`, fijado el 29-oct antes de ver resultados): saca días
  con el cierre fuera de [mínimo, máximo] o con una mecha aislada. Saca 4 días del panel.
- Calibración congelada con 2007-11-20 a 2013-12-31 (como en el avance): VAR(1), Σ_ε, R y
  B = 59,97 (percentil 95 menos media de la suma de Mahalanobis en ventanas de 10 días).
- Conjuntos (ventanas no solapadas de 11 días):

  | Conjunto | Período | Ventanas | Uso |
  | :--- | :--- | ---: | :--- |
  | Desarrollo | 2007-11 a 2013 | | calibración |
  | Validación | 2014-2019 | 117 | ya usado en la beta; diseño y depuración |
  | Extremo | 2020 | 19 | límites de seguridad |
  | Prueba | 2021-2025 | 98 | se abre una vez, después del tag |

## 3. Políticas

| Política | Rol |
| :--- | :--- |
| d2 | agente principal: expectiminimax de profundidad 2, nodo del mercado mixto, puntos sigma en el primer nivel, extensión adversarial de un paso en la hoja |
| d1 | ablación de profundidad |
| estática t0 | pipeline fijo (prueba de agencia, condición 5) |
| robusta1 | agéntica simple sin árbol (regla robusta de un paso) |
| robusta amortizada H = 2, 3 | separa amortizar el costo de replanificar (consejo 3) |
| predictiva | pronóstico VAR y menor ES de mañana |
| recocido, objetivo modelo | metaheurística en lazo abierto contra el modelo de planificación (32 escenarios), con el mismo presupuesto de evaluaciones de ES que d2: 25.919 iteraciones |
| recocido, objetivo semilla | cota oráculo descriptiva: optimiza contra la realización exacta del episodio |

Todas parten del mismo portafolio (menor ES en t0). El agente planifica siempre con p = 0,3 y el B
calibrado.

Exploraciones en validación, cada una con su regla de adopción escrita antes de correr
(`registro_exploracion.md`), ninguna adoptada: E2, creencia adaptativa sobre la probabilidad de
ataque (29-oct); E3, rotar solo con una ventaja mínima sobre mantener. Se informan como
descartadas y no se corren sobre la prueba.

## 4. Mundos y desajuste

- **Histórico:** volatilidad realizada; el agente infiere B̂ de la sorpresa al alza.
- **Adversarial:** el residuo sale del modelo y un adversario voraz ataca cada día con
  probabilidad p_eval. Semilla del episodio j: 1000 + j, igual para todas las políticas.
- **Celda confirmatoria:** p_eval = 0,3, adversario voraz, B_eval = B, presupuesto observado,
  c0 = 0,004. Incluso esta celda está desajustada respecto del modelo del agente, porque el
  adversario voraz no mira adelante y el nodo MIN del árbol sí.
- **Cruz descriptiva** en c0 = 0,008, un factor por vez: p_eval ∈ {0,1; 0,5; 1}, B_eval ∈ {0,5; 2}·B,
  adversario que guarda presupuesto (no ataca los primeros 7 días), presupuesto inferido de la
  sorpresa en vez de observado. Agentes d1 y d2 contra robusta1.

## 5. Hipótesis y pruebas

Mejora relativa por ventana Δ_j = (L_base − L_agente)/L_base. El umbral de 1 % es relativo.
Familias de tres c0 (0,002; 0,004; 0,008) corregidas con Holm, α = 0,05.

| Hipótesis | Afirmación | Prueba |
| :--- | :--- | :--- |
| H1 (agencia) | en cada mundo, d2 reduce L en al menos 1 % respecto de la estática | Wilcoxon unilateral sobre Δ_j − 0,01, Holm por mundo |
| H2 (anticipación) | en el adversarial, la ventaja de d2 sobre robusta1 crece con el costo | pendiente por ventana de Δ_j contra log c0, Wilcoxon unilateral sobre las pendientes; además superioridad con umbral por celda, Holm |
| H2b (secundaria) | lo mismo contra la robusta amortizada H = 2 y H = 3 | igual que H2 |
| H3 (precio de la robustez) | en el histórico, d2 no pierde más de 1 % frente a la predictiva | Wilcoxon unilateral sobre Δ_j + 0,01, Holm |

H1 y H3 se reportan tal como salgan. En validación, H1 en el histórico no supera el umbral con c0
medio y alto. Ese resultado se informa y se discute como precio de la robustez. La superioridad sin
umbral en el histórico se reporta solo como resultado exploratorio.

## 6. Límites de seguridad

- Mandato: lo garantiza el escudo; se cuentan las violaciones (se espera cero).
- Riesgo diario, límite relativo a un portafolio de referencia: ES del día ≤ k × el ES del
  portafolio de menor riesgo con volatilidad μ. Fuente: CESR/10-788 (2010), Guidelines on Risk
  Measurement and the Calculation of Global Exposure and Counterparty Risk for UCITS, Box 12, p. 24:
  con el enfoque de VaR relativo, el VaR del fondo no puede superar el doble del VaR de su portafolio
  de referencia (CESR_2010_10-788_riesgo_exposicion_global_UCITS.pdf).
  Límite principal k = 2 (el tope regulatorio) y k = 1,5 como límite interno más estricto, en
  sensibilidad. La beta usó 1,5; la validación del 29-oct reporta los dos.
- Escenarios: 19 ventanas de 2020 (histórico y adversarial) y 11 escenarios fijos (2Δ en cada
  mercado, 2Δ simultáneo, tres días de 1Δ en cada mercado). Cada exceso se clasifica como
  "mandato contra límite" (el gestor ya estaba en el piso) o "decisión".

## 7. Trazas

Todas las ventanas y todas las políticas, una línea JSON por día: percibido, estado (w, B̂,
pronóstico), decisión (valor de la raíz, tres mejores acciones, justificación) y resultado.

## 8. Reproducción

`uv run python -m agente.reproducir` regenera validación. La prueba se abre con
`--conjunto prueba --abrir-prueba`, una sola vez, después del tag.

## 9. Desviaciones respecto del avance

| Avance | Ahora | Razón |
| :--- | :--- | :--- |
| Evaluación en 2014-2019 | Prueba en 2021-2025; 2014-2019 es validación | la beta ya usó 2014-2019 para elegir la configuración |
| Profundidad 1 | Profundidad 2 principal, 1 como ablación | observación 1 de la profesora; d1 equivale a la robusta con medio costo cuando Φ = 0 |
| Segundo índice sin nombre | IPSA (Investing.com) | observación 5 |
| Mercado que ataca con probabilidad p | Ídem, con p_eval separado del p del agente y una cruz de desajuste | observación 2 |
| Hoja "de quiescencia" | Extensión adversarial de un paso | AIMA p. 158 usa quiescencia para otra cosa |
| Tres líneas base | Más la robusta amortizada y el recocido (comprometido en el avance) | consejo 3 |
| Congelamiento el 14-nov | Congelamiento el 20-nov | atraso del calendario; la prueba sigue sin abrir hasta después de congelar |
| Límite de riesgo sin fijar | k = 2 principal, k = 1,5 en sensibilidad | CESR/10-788, Box 12 |
