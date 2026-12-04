# Notas de tesis — pistacho Jocolí
Universidad Austral · Maestría en Ciencia de Datos

---

## Qué hay hecho

### Módulo 0 — análisis climático histórico

- Descarga de datos ERA5-Land desde Open-Meteo, caché en parquet local
- Temperatura máxima media de verano (enero-febrero), con Mann-Kendall + Sen's Slope + LOWESS + IC 95%
- Frecuencia de días extremos: > 35, > 38 y > 40 °C
- Boxplots de Tmax por décadas y anomalías respecto al período base 1990-2020
- GDD de agosto a octubre (período de brotación), base 10 °C
- Déficit hídrico anual (ET0 - precipitación), con tendencia Mann-Kendall
- Índice de aridez de De Martonne con clasificación automática
- Horas de frío mayo-septiembre, umbral < 7 °C
- Validación de la distribución de horas de frío: Shapiro-Wilk + comparación por AIC entre Normal, Log-normal y Gamma
- Rachas máximas de días consecutivos con Tmax > 38 °C y > 40 °C
- DataFrame `df_features` con 11 indicadores anuales, exportado a parquet
- Matriz de correlación entre todas las variables
- Síntesis agronómica con texto descriptivo en cada sección

### Módulo 1 — simulación de Monte Carlo

- 10.000 iteraciones, horizonte de 20 años
- Cuatro fuentes de variabilidad combinadas:
  - horas de frío con función de transferencia (penalidad si < 800 hs, sin penalidad si >= 1.000 hs)
  - vecería modelada como cadena de Markov binaria (año alto / año bajo)
  - falla de plantas con distribución Beta
  - precio con distribución triangular, tres escenarios (pesimista / base / optimista)
- Gráficos de percentiles P10 / P50 / P90 por año
- Distribución del VAN al año 20 por escenario

---

## Resuelto

### El VAN era solo de ingresos brutos, no un modelo de negocio

Resuelto el 2026-07-04. `src/costos.py` tiene `ParametrosCostos` (CAPEX/OPEX
calibrados por hectárea contra el plan de negocio real, ver `data/external/`).
`run_monte_carlo()` en `src/monte_carlo.py` calcula el flujo de caja neto
(ingresos - OPEX - CAPEX inicial) en vez de ingresos brutos, y `resumen_financiero()`
devuelve VAN neto, TIR y año de recupero por simulación.

### No había análisis de sensibilidad

Resuelto el 2026-07-07. `src/sensibilidad.py` corre índices de Sobol (S1 y ST)
con SALib directamente sobre el simulador real (`run_monte_carlo_antitetico`
+ `resumen_financiero`), por separado para cada escenario de precio (el
parámetro `escenario` es categórico, Sobol necesita variables continuas).
Notebook: `notebooks/03_sensibilidad_sobol.ipynb`. Hallazgo principal:
`tasa_descuento` domina la varianza del VAN en los tres escenarios; el
segundo lugar (`capex_extra_pct` vs. `hectareas`) depende del escenario de
precio.

### No había reducción de varianza

Resuelto el 2026-07-07. `run_monte_carlo_antitetico()` en `src/monte_carlo.py`
genera cada fuente de variabilidad (vecería, horas de frío, calor,
supervivencia, precio) transformando uniformes antitéticos vía la PPF de la
distribución correspondiente. Verificado: 69,3% de reducción de varianza del
estimador (no de la varianza "pooled" de las muestras, que no es la métrica
correcta — ver la nota metodológica en `notebooks/01_monte_carlo.ipynb`).

### El precio se simulaba triangular e independiente por año, sin memoria

Resuelto el 2026-07-11/12. `simulate_prices()` asumía un sorteo independiente
por año (sin autocorrelación), lo que descarta cualquier persistencia real
del precio de un commodity angosto como el pistacho. Se calibró un AR(1)
sobre los retornos logarítmicos (no sobre el nivel de precio) con datos reales
de FRED (serie `WPU01190106`, PPI mensual, BLS, 1991-2026):

- `src/data/price_fetcher.py` — descarga y cachea el índice mensual (`data/raw/precio_pistacho_fred.parquet`).
- `src/data/price_features.py` — serie anual, retornos log y diagnóstico de autocorrelación.
- `notebooks/04_calibracion_precio.ipynb` — diagnóstico documentado, citable en la tesis.
- `src/precio_estocastico.py` — generador `simulate_prices_ar1()` / `simulate_prices_ar1_antitetico()`.
- `run_monte_carlo_precio_historico()` en `src/monte_carlo.py` — integra el AR(1) al simulador real (`simulate_prices()`/`ESCENARIOS_PRECIO` quedan intactos como referencia/comparación).
- `src/dataset_ml.py` — barre la incertidumbre del drift (`precio_drift_anual`) como parámetro de entrada del dataset ML.

Calibración (serie completa 1991-2026, n_obs=35 retornos anuales): ADF sobre
el nivel no rechaza raíz unitaria (estadístico=-1,0715, p=0,726) — no hay
sustento para modelar reversión a un nivel de precio de largo plazo (se
descartó un Ornstein-Uhlenbeck sobre log(precio)). El AR(1) sobre retornos da
`phi=-0,265423` (p=0,131, no significativo al 5% pero económicamente
relevante por el efecto de composición a 20 años) y `sigma_eps=0,137358`. El
drift (`c`) se dejó en `0,008` (no la estimación puntual de la serie completa,
`0,031127`): el IC95% del drift es amplio (aprox. [-2%, +7%]), así que se usó
una calibración más conservadora sobre la ventana reciente 2010-2026 en vez de
reclamar la precisión que la estimación puntual no tiene.

Se había descartado antes un GBM puro (retornos i.i.d.): el ADF tampoco lo
rechaza, pero componer 20 años de volatilidad sin corrección da colas
económicamente implausibles (P90 del precio año 20 ≈ USD 53/kg en el
escenario optimista). El AR(1) achica esa cola a ≈USD 28/kg con el drift
conservador, manteniendo el ancla por escenario (`pesimista=7.0`,
`base=9.5`, `optimista=13.0` USD/kg — misma moda que `ESCENARIOS_PRECIO`).

Validado además que `P(VAN<0)` sube de 0,64% (precio triangular) a ~17% con
el AR(1): no es una regresión, es la corrección de un sesgo del modelo viejo,
que trataba el riesgo de precio como idiosincrático (se diluye en 15 años de
producción) cuando en realidad es sistemático/persistente.

### No había dataset sintético para ML

Resuelto el 2026-07-11 (commit `06b7472`). `src/dataset_ml.py` barre el
espacio de parámetros con Latin Hypercube Sampling (8 parámetros continuos
de `ESPACIO_PARAMETROS` × 3 escenarios de precio) y evalúa el simulador real
en cada punto (`run_monte_carlo_precio_historico` + `resumen_financiero`),
generando un dataset para *emular* el simulador (surrogate modeling), no para
predecir un rendimiento agroclimático observado. Salida en
`data/processed/dataset_ml_{train,test}.parquet` (2400 y 600 filas × 19
columnas; train y test son diseños LHS independientes, semillas 42 y 2026).
Targets: `van_neto_medio_usd` (regresión) y `prob_van_negativo` (riesgo).
`src/entrenar_modelo.py` entrena Random Forest y LightGBM sobre él (commit
`d2d2474`). Última regeneración: 2026-08-28 (Fase 3, ver la entrada de esa
fecha más abajo) — sin cambios numéricos.

### Superficie por defecto seguía en 25 ha y el CAPEX/OPEX eran 100% determinísticos dentro del Monte Carlo

Resuelto el 2026-08-26. Dos cambios relacionados sobre `src/monte_carlo.py` y
`src/costos.py`:

**1. Hectáreas por defecto: 25 → 50 ha.** `HECTAREAS` en `src/monte_carlo.py`
y el default de `hectareas` en `ParametrosCostos` (`src/costos.py`) pasan a
50.0, como parámetro libre de punta a punta (`ParametrosMC.hectareas` sigue
sincronizando automáticamente a `ParametrosCostos.hectareas` vía
`_resolver_params_costos()`, sin cambios ahí). Se confirmó que no queda
ningún otro número hardcodeado a 25 ha en el motor: el único otro `25` en
`src/` es el rango inferior del barrido LHS de `hectareas` en
`dataset_ml.py` (`(25.0, 100.0)`), que es un límite de sweep, no un default,
y queda fuera del alcance de este cambio. `notebooks/01_monte_carlo.ipynb`
ahora imprime `params.hectareas` explícitamente y aclara en la intro que la
escala por defecto es 50 ha.

**2. CAPEX y OPEX ahora tienen una fuente de variabilidad estocástica dentro
de cada iteración del Monte Carlo** (antes, la única variabilidad de costos
en todo el repo era el barrido `capex_extra_pct` de `dataset_ml.py`, fijo
por punto del diseño LHS, no ruido dentro de las 10.000 iteraciones que
arman la distribución del VAN):

- CAPEX: se separó `data/external/capex.csv` en un componente FIJO
  (`capex_inicial_ha`, ítems con `costeado=SI`, sin cambios) y uno
  ESTOCÁSTICO nuevo (`simulate_capex_extra()`/`simulate_capex_extra_antitetico()`
  en `src/monte_carlo.py`): dos triangulares independientes, riego
  (USD 2.800/3.250/3.500 por ha) y pozo de agua (USD 800/1.320/1.600 por
  ha), calibradas con los rangos de mercado investigados en
  `data/external/capex_estimaciones_web.csv` (confianza "media" y "baja"
  respectivamente). Se simulan por separado y se suman, en vez de aproximar
  la suma con una triangular equivalente por momentos — más simple de
  mantener y sin el error de encajar esa suma en una forma que no le
  corresponde. Desmonte/nivelación/subsolado (solo estimación puntual, sin
  rango, confianza "muy baja"), represa/cisterna y paneles solares
  (confianza "sin_dato"/sin estimar) quedan explícitamente FUERA de esta
  distribución: son riesgo real no cuantificado, no ruido modelable —
  ponerles un rango inventado habría disfrazado de precisión modelada algo
  que en realidad es falta de dato. El CAPEX total simulado sigue siendo un
  piso, no el costo total esperado del proyecto.
- OPEX: no hay ningún rango investigado todavía para OPEX pre-productivo ni
  productivo (a diferencia del CAPEX, donde sí hay cotizaciones de mercado).
  Se agregó `simulate_opex_multiplicador()`/`simulate_opex_multiplicador_antitetico()`:
  una triangular simétrica ±15% (`ParametrosCostos.opex_variacion_pct`),
  con el mismo criterio que `precision_factor_frio`/`precision_factor_calor`
  en `ParametrosMC` — un punto de partida razonable y declarado como tal,
  pendiente de calibrar con datos reales de costos operativos de otras
  fincas, no una afirmación empírica.
- Implementación: un solo draw de CAPEX extra por simulación (el CAPEX
  ocurre una vez) y un solo multiplicador de OPEX por simulación (aplicado
  a todos los años — la incertidumbre es "este proyecto resultó más/menos
  caro de lo presupuestado", no ruido año a año). Ambas fuentes tienen
  versión antitética siguiendo el mismo patrón de
  `_generar_uniformes_antiteticos()` que ya usan frío/calor/precio, así que
  `run_monte_carlo_antitetico()` y `run_monte_carlo_precio_historico()`
  siguen teniendo reducción de varianza también en esta fuente nueva
  (verificado: ~70,8% de reducción de varianza del estimador con la nueva
  fuente incluida, vs. ~69,3% documentado antes solo con frío/calor/precio).
  No se rompió la firma pública de `run_monte_carlo()` /
  `run_monte_carlo_antitetico()` / `run_monte_carlo_precio_historico()`; se
  agregó una columna nueva (`capex_extra_estocastico_usd`), sin tocar las
  existentes. `resumen_financiero()` se actualizó para sumar
  `costos.capex_inicial` (fijo) + esa columna nueva (estocástico) al
  calcular TIR y año de recupero — antes solo usaba el fijo, lo cual habría
  quedado inconsistente con el `van_neto_usd` ya calculado con ambos
  componentes.

Resultado a 50 ha (10.000 simulaciones, escenario base, semilla 42), sobre
`van_neto_usd` al año 20:

| | Antes (25 ha, costos deterministas) | Después (50 ha, costos deterministas) | Después (50 ha, CAPEX/OPEX estocásticos) |
|---|---|---|---|
| Media | USD 747.916 | USD 1.267.333 | USD 1.273.871 |
| P10 | USD 393.790 | USD 559.079 | USD 539.401 |
| P50 | USD 758.003 | USD 1.287.506 | USD 1.295.835 |
| P90 | USD 1.090.515 | USD 1.952.529 | USD 1.977.604 |
| P(VAN<0) | 0,48% | 0,65% | 1,72% |

La columna "50 ha, costos deterministas" aísla el efecto de escala puro
(duplicar hectáreas duplica aproximadamente ingresos, CAPEX y OPEX, por eso
el salto grande en todas las métricas). La comparación relevante para esta
tarea es esa columna contra la de la derecha: agregar la variabilidad de
CAPEX/OPEX no mueve mucho la media ni la mediana (como se esperaba: las
triangulares nuevas están centradas en sus valores deterministas previos),
pero SÍ ensancha la cola izquierda — `P(VAN<0)` pasa de 0,65% a 1,72%,
principalmente por la cola alta de riego+pozo (el CAPEX estocástico extra
tiene media USD 221.112 y desvío USD 10.959 a 50 ha) combinada con años de
OPEX más caro de lo presupuestado. Pendiente para el próximo paso: revisar
si `sensibilidad.py`/`dataset_ml.py` deben incorporar estos nuevos
parámetros al barrido de Sobol/LHS (hoy los ignoran, ya que usan
`ParametrosCostos()` con los defaults nuevos pero no los barren como
variables de entrada).

### No había forma de desactivar el CAPEX/OPEX estocástico sin romper `rng.triangular`

Resuelto el 2026-08-26. La entrada anterior (misma fecha, arriba) agregó
CAPEX/OPEX estocásticos pero sin ninguna forma real de compararlos contra el
modelo determinístico: el intento obvio (`opex_variacion_pct=0.0` y
triangulares de CAPEX con `low=mode=high`) fallaba con
`ValueError: left == right`, porque `rng.triangular` de NumPy no acepta
ancho cero.

Se agregó `capex_opex_estocastico: bool = True` a `ParametrosMC`
(`src/monte_carlo.py`) y se propaga a las cuatro funciones de simulación
(`simulate_capex_extra`, `simulate_capex_extra_antitetico`,
`simulate_opex_multiplicador`, `simulate_opex_multiplicador_antitetico`) vía
un parámetro `estocastico`. En `False`, cada función devuelve directamente
`capex_extra=0` / `opex_multiplicador=1.0` para las N iteraciones, sin
llamar a `rng.triangular` ni a la PPF de `triang_dist`. Independientemente
del flag, también se agregaron los helpers `_triangular_o_constante()` /
`_triangular_ppf_o_constante()`: si algún `low`/`high` pasado explícito da
ancho cero (`np.isclose`), devuelven un array constante en `mode` en vez de
fallar — defensivo para el caso en que alguien arme un `ParametrosCostos`
con rangos angostos a mano, no solo para el flag.

**Importante:** `capex_opex_estocastico=False` NO es equivalente al
workaround con épsilon usado antes de esta entrada. El workaround dejaba el
CAPEX de riego+pozo en su valor MODAL (~USD 221.112 a 50 ha) con varianza
casi nula; el flag en `False` saca el CAPEX de riego+pozo del todo
(`capex_extra=0`), reproduciendo el comportamiento previo a que existiera
esta fuente de variabilidad. Por eso los números de "determinista" de esta
tabla no coinciden con los de la entrada anterior — no es un error, son dos
nociones distintas de "determinista".

Resultado a 50 ha, 10.000 simulaciones, semilla 42, **escenario de precio
`base`** (el default de `ParametrosMC.escenario`), sobre `van_neto_usd` al
año 20, usando el flag (sin ningún workaround):

| Métrica | `capex_opex_estocastico=False` | `capex_opex_estocastico=True` |
|---|---|---|
| VAN medio | USD 1.495.833 | USD 1.273.871 |
| VAN P10 | USD 787.579 | USD 539.401 |
| VAN P50 | USD 1.516.006 | USD 1.295.835 |
| VAN P90 | USD 2.181.029 | USD 1.977.604 |
| P(VAN<0) | 0,48% | 1,72% |
| TIR media | 0,1141 | 0,1077 |

La diferencia entre columnas acá es más grande que la de la tabla anterior
porque combina dos efectos: (a) agregar el CAPEX de riego+pozo (que en
`False` es cero, no su modo) y (b) la variabilidad alrededor de ese CAPEX y
del OPEX. `P(VAN<0)` en `False` (0,48%) coincide con el número histórico de
"25 ha, costos deterministas" de la entrada anterior porque en ambos casos
no hay CAPEX de riego/pozo ni variación de OPEX — la única diferencia entre
esos dos es la escala (25 vs. 50 ha), que no cambia `P(VAN<0)` en este
modelo (ver el diagnóstico de `hectareas` en `notebooks/03_sensibilidad_sobol.ipynb`:
CAPEX, OPEX e ingresos escalan linealmente con `hectareas`, y `rendimiento`/
`precio` no dependen de `hectareas` en absoluto). Con la misma semilla, la
secuencia de sorteos de rendimiento y precio es idéntica en ambas corridas
(el consumo de `rng` para esas dos fuentes ocurre antes de tocar
`capex_opex_estocastico`), así que `VAN_50ha = 2 × VAN_25ha` simulación por
simulación cuando no hay CAPEX/OPEX estocástico -- el signo de esa igualdad
no cambia, por eso el 0,48% es exactamente igual, no una coincidencia de
redondeo.

**Validación agregada tras `/code-review ultra`:** `ParametrosCostos.__post_init__()`
ahora rechaza con `ValueError` (mensaje explícito) un `opex_variacion_pct`
fuera de `[0, 1)` (fuera de ese rango la triangular del multiplicador de
OPEX puede sortear un valor <= 0, invirtiendo el signo del OPEX en
`flujo_caja_neto`) y cualquier triangular de CAPEX riego/pozo con
`low > mode` o `mode > high`. Confirmado que los valores actuales (0.15 y
los rangos calibrados desde `capex.csv`/`capex_estimaciones_web.csv`) pasan
la validación sin cambiar ningún resultado de la tabla de arriba.

### Correlación empírica frío/calor: modelada pero apagada por defecto

Resuelto el 2026-08-27. Módulo 0 (`data/processed/features_climaticas.parquet`,
35 años ERA5-Land Jocolí 1990-2024) mostró una correlación de Pearson entre
horas de frío y `tmax_media_verano_c` de **r = -0,2894** (p = 0,0918, n = 35).

**Fundamentación estadística de por qué NO es significativa al 5%:**
- Test t sobre el coeficiente: t(33) = -1,737, p = 0,092 (dos colas) — no
  rechaza H0: r=0 al nivel convencional.
- IC 95% de Fisher (transformación z, arctanh): **[-0,568; 0,049]** — incluye
  el cero con margen amplio, así que el signo del efecto poblacional no está
  determinado por estos datos.
- Potencia con n=35 para detectar un r de esta magnitud (alpha=0,05, dos
  colas): **~39%** — muy por debajo del 80% convencional. Con esta muestra,
  el test tiene más probabilidad de NO detectar el efecto aunque exista que
  de detectarlo.

**Decisión:** se agregó `ParametrosMC.correlacionar_frio_calor: bool = False`
(`src/monte_carlo.py`) con el mismo criterio que `capex_opex_estocastico`:
apagado por defecto porque la evidencia es marginal, disponible para
análisis de robustez explícito.

**BUG DE IMPLEMENTACIÓN CORREGIDO (2026-08-27, detectado por `/code-review
ultra`):** la primera versión de este mecanismo aplicaba la cópula gaussiana
sobre los FACTORES finales `factor_frio`/`factor_calor` — es decir, sobre el
ruido Beta residual que se agrega DESPUÉS de la función de transferencia
climática — en vez de sobre las variables climáticas crudas (`horas_frio`,
`tmax_verano`), que es donde efectivamente se midió `r=-0,2894`. Como la
mayor parte de la varianza de cada factor viene del driver climático y no
del ruido residual, esa versión diluía la correlación lograda a **≈-0,03**
en la práctica (verificado numéricamente, n=50.000), no los -0,29
documentados — un desajuste de capas, no un error de signo ni de fórmula.
Esta sección fue **reescrita**, no solo corregida: el mecanismo cambió de
raíz y toda la validación de robustez de abajo se volvió a correr desde
cero, porque los números de la versión anterior correspondían a un efecto
~10x más débil que el real.

**Mecanismo corregido:** la correlación (`CORR_HORAS_FRIO_TMAX_VERANO =
-0,2894`) se aplica entre las variables climáticas crudas `horas_frio` y
`tmax_verano` vía **cópula gaussiana** (`_muestrear_clima_correlacionado()`):
como ambas tienen marginal Normal, la cópula se reduce a una combinación
lineal de dos normales estándar por Cholesky (`Z1`, `rho·Z1 +
sqrt(1-rho²)·Z2`) escaladas y centradas en su propia media/desvío — no hace
falta pasar por `U=Phi(Z)` ni por una PPF, a diferencia de cuando el
marginal es una Beta. El ruido Beta que se aplica después sobre cada factor
(`_muestrear_beta_por_media`) queda **sin cambios y sin correlacionar en
ambas ramas del flag** — recibe como entrada valores de horas/tmax_verano ya
correlacionados cuando el flag está en `True`, pero el muestreo del ruido en
sí es siempre independiente y usa el mismo `rng.beta` en las dos ramas (esto
además resuelve, por diseño, un hallazgo separado del mismo review: antes
las ramas True/False muestreaban la Beta con dos algoritmos distintos —
`rng.beta` vs. `beta.ppf(norm.cdf(z),...)` — lo cual mezclaba "efecto de la
correlación" con "efecto de cambiar de algoritmo de muestreo" en la
comparación con semilla fija; ahora ambas ramas usan exactamente el mismo
muestreo de ruido). `_muestrear_clima_correlacionado_antitetico()` es la
versión con variables antitéticas, siguiendo el mismo patrón que el resto
del motor. Con el flag en `False`, el orden de consumo de `rng` en
`simulate_yields()`/`simulate_yields_antitetico()` sigue siendo idéntico al
de antes de agregar esta fuente (verificado: la fila
`correlacionar_frio_calor=False, semilla=42` de la tabla de abajo reproduce
exacto el mismo valor que antes del fix y que la columna "CAPEX/OPEX
estocásticos" de la entrada anterior — el bug y su corrección solo tocaron
la rama `True`).

Sigue habiendo una limitación inherente en la comparación True vs. False con
semilla fija, documentada en el docstring de `simulate_yields()`: activar el
flag cambia el orden en que Cholesky consume el stream de `rng`, así que una
comparación realización-por-realización no aísla `100%` el efecto de la
correlación — por eso la validación de abajo compara distribuciones
agregadas (10.000 simulaciones, 3 semillas), no pares de corridas individuales.

**Validación de robustez** — 50 ha, 10.000 simulaciones, escenario base,
`capex_opex_estocastico=True`, `run_monte_carlo()`, sobre `van_neto_usd` al
año 20, con 3 semillas por valor del flag para poder comparar el efecto del
flag contra el ruido de muestreo entre semillas del propio Monte Carlo.
**Tabla completa re-corrida con el mecanismo corregido** (script:
`notas/robustez_correlacion_frio_calor.csv`; los valores de la fila `False`
son idénticos a los de la versión anterior de esta tabla, como corresponde
ya que el bug solo afectaba la rama `True`):

| `correlacionar_frio_calor` | semilla | VAN medio | VAN P10 | VAN P50 | VAN P90 | P(VAN<0) | TIR media |
|---|---|---|---|---|---|---|---|
| False | 42   | USD 1.273.871 | USD 539.401 | USD 1.295.835 | USD 1.977.604 | 1,72% | 0,10773 |
| False | 123  | USD 1.284.467 | USD 560.541 | USD 1.307.785 | USD 1.978.445 | 1,79% | 0,10792 |
| False | 2026 | USD 1.284.341 | USD 538.747 | USD 1.311.510 | USD 1.998.751 | 1,84% | 0,10793 |
| True  | 42   | USD 1.268.817 | USD 552.352 | USD 1.283.303 | USD 1.964.856 | 1,44% | 0,10766 |
| True  | 123  | USD 1.275.711 | USD 551.527 | USD 1.297.385 | USD 1.964.454 | 1,55% | 0,10776 |
| True  | 2026 | USD 1.277.296 | USD 544.006 | USD 1.308.047 | USD 1.967.939 | 1,66% | 0,10780 |
| **False, media±d.e. entre semillas** | | **1.280.893 ± 6.082** | **546.230 ± 12.398** | | | **1,78% ± 0,06 pp** | 0,10786 |
| **True, media±d.e. entre semillas** | | **1.273.941 ± 4.508** | **549.295 ± 4.599** | | | **1,55% ± 0,11 pp** | 0,10774 |

**Chequeo de robustez (diferencia entre flags vs. ruido entre semillas):**
- VAN medio: la diferencia entre flags (-USD 6.952, -0,54%) ahora es del
  mismo orden que el desvío entre semillas (USD 4.500–6.100) — más grande
  que la diferencia de -USD 860 que arrojaba la versión con el bug, pero
  sigue sin ser claramente distinguible del ruido de muestreo con solo 3
  semillas por grupo.
- TIR media: diferencia entre flags ≈-0,00012 (recalculada desde los valores
  exactos de la tabla; la versión anterior de esta línea decía "~0,00003",
  que también estaba mal — el valor correcto de la versión *anterior* del
  mecanismo era ≈0,0000026, no 0,00003, un segundo error aritmético en esta
  sección que `accc6fa` no llegó a corregir). Con el mecanismo nuevo la
  diferencia real (-0,00012) es del mismo orden que el desvío entre semillas
  (0,00008–0,00011).
- P(VAN<0): diferencia entre flags (**-0,23 pp**, 1,78%→1,55%) — esta es la
  señal más clara de las cuatro métricas: 2–4 veces el desvío entre semillas
  (0,06–0,11 pp), en la dirección que predice la hipótesis de cobertura
  natural (activar la correlación negativa REDUCE la probabilidad de VAN
  negativo).
- VAN P10: diferencia entre flags (+USD 3.065, 546.230→549.295) — con el
  mecanismo corregido esta es ahora la señal MÁS débil de las cuatro, muy
  por debajo del desvío entre semillas (USD 4.599–12.398). La versión con el
  bug había mostrado acá la señal más fuerte (+USD 13.651) — ese resultado
  no se sostiene con la correlación real y correctamente ubicada; fue en
  buena medida un artefacto de qué seeds tocaron el grupo `True` diluido,
  no evidencia genuina de cobertura natural vía P10.

**Conclusión:** con el mecanismo corregido, el efecto de
`correlacionar_frio_calor` sobre el resultado financiero es más grande que
lo que sugería la versión con el bug (la diferencia en VAN medio pasó de
-USD 860 a -USD 6.952, casi 8x), pero para VAN medio y TIR media sigue
siendo del mismo orden que el ruido de muestreo entre semillas — no
concluyente con solo 3 semillas por grupo. La señal más clara y consistente
con la hipótesis de cobertura natural (frío malo y calor malo tienden a no
coincidir) aparece ahora en `P(VAN<0)`, no en el P10 como sugería
erróneamente la versión con el bug. Esto sigue siendo coherente con que
r=-0,2894 no sea estadísticamente significativo al 5% (IC95% cruza el cero,
potencia ~39%): el efecto financiero es real y algo más grande de lo
estimado originalmente, pero no lo bastante fuerte ni consistente entre
métricas como para justificar modelar esta dependencia como parte del motor
"oficial". Se mantiene la decisión de dejar el flag apagado por defecto,
disponible como análisis de sensibilidad explícito — con la salvedad de que,
a diferencia de la conclusión anterior, ahora hay evidencia algo más sólida
(P(VAN<0) separado 2–4x del ruido de semillas) de que el efecto no es
enteramente despreciable, y valdría la pena repetir esta validación con más
de 3 semillas si en algún momento se necesita una conclusión firme al
respecto.

### `dataset_ml.py` y `sensibilidad.py` fijan CAPEX/OPEX estocástico y correlación frío/calor en `False`

Resuelto el 2026-08-28 (Fase 3). Cierra el pendiente detectado por
`/code-review ultra` el 2026-08-26 (detalle del problema al final de esta
entrada).

**Decisión:** `src/dataset_ml.py` (`evaluar_punto()`) y `src/sensibilidad.py`
(`_evaluar_metrica()`) ahora construyen `ParametrosMC` con
`capex_opex_estocastico=False` y `correlacionar_frio_calor=False` **explícitos**
(antes heredaban el default del motor `capex_opex_estocastico=True` en
silencio). Fundamentación: el barrido LHS mide sensibilidad a los parámetros
de `ESPACIO_PARAMETROS`, y Sobol descompone la varianza atribuible a las 6
variables de `PROBLEMA_SOBOL`. El ruido de CAPEX/OPEX estocástico y la
correlación frío/calor son fuentes de variabilidad intra-simulación que las
Fases 1-2 agregaron al motor y que **no son inputs controlados** de ninguno de
los dos diseños: dejarlas activas mete varianza no atribuible a ningún factor
del barrido/Sobol. El NIVEL de CAPEX se sigue barriendo, vía el parámetro
`capex_extra_pct` que multiplica `capex_inicial_ha` — ese sí es un input
controlado del diseño y no cambia. De las dos alternativas que estaban
planteadas (fijar los flags en `False`, o sumar `capex_riego_*_ha` /
`capex_pozo_*_ha` / `opex_variacion_pct` como variables del barrido) se tomó
la primera, más simple.

**Regeneración desde cero, comparada contra las salidas anteriores** (motor en
`4bbc634..3bac94e`, semillas sin cambios):

| Salida | Resultado |
|---|---|
| `dataset_ml_train.parquet` (2400×19) / `_test.parquet` (600×19) | **byte-idénticos** a la versión commiteada (`DataFrame.equals` = True sobre las 3000 filas). `van_neto_medio_usd` y `prob_van_negativo` no se movieron ni un centésimo. Regeneración: train 529s + test 118s. |
| `sobol_indices.parquet` (VAN medio) | **byte-idéntico** (max \|ΔS1\| = max \|ΔST\| = 0). Ranking ST (promedio entre escenarios) sin cambios: `tasa_descuento` (≈0,893) ≫ `hectareas` (0,076) > `capex_extra_pct` (0,038) > `p_bajo_si_alto` (0,005) ≫ `precision_factor_frio`/`_calor` (≈1e-7). |
| `sobol_indices_riesgo.parquet` (`prob_van_negativo`) | **byte-idéntico**. Ranking ST sin cambios: `tasa_descuento` (≈0,934) ≫ `capex_extra_pct` (0,158) > `p_bajo_si_alto` (0,020) ≫ `precision_factor_frio`/`_calor` (≈3e-4 / 1e-4) > `hectareas` (0,000). |

El resultado es idéntico —no "parecido"— porque el dataset y las corridas de
Sobol anteriores (julio 2026) se generaron **antes** de que existieran
`capex_opex_estocastico` y `correlacionar_frio_calor` (Fases 1-2), es decir, ya
reflejaban el comportamiento `False` de ambos flags. Las ramas `False` del
motor preservan exactamente el orden de consumo de `rng` previo a esas fases
(verificado en la revisión de Fase 2), así que fijar los flags no altera
ningún sorteo. El valor de este paso es dejar la elección **explícita en el
código y documentada**, no un cambio numérico.

**Modelos surrogate re-entrenados** (`src/entrenar_modelo.py` sobre el dataset
regenerado; sin cambios de código, solo re-ejecución; R² en el test set, un
diseño LHS independiente del de train):

| Target | Random Forest R² | LightGBM R² |
|---|---|---|
| `van_neto_medio_usd` | 0,9861 | 0,9926 |
| `prob_van_negativo` | 0,9913 | 0,9953 |

Los cuatro siguen por encima de 0,98 (el umbral que ya se tenía). Como el
dataset es idéntico y la semilla de entrenamiento es fija, estos R² coinciden
con los de la corrida anterior — el re-entrenamiento confirma reproducibilidad,
no aporta números nuevos.

**El problema que esto cierra** (detectado por `/code-review ultra` el
2026-08-26, sobre el commit que agregó `capex_opex_estocastico`):
`evaluar_punto()` y `_evaluar_metrica()` armaban `ParametrosMC` sin pasar
`capex_opex_estocastico`, heredando el default `True`: cada punto del barrido
LHS / cada evaluación de Sobol arrastraba ruido de CAPEX/OPEX que no era
feature de `ESPACIO_PARAMETROS` ni variable de `PROBLEMA_SOBOL`, contaminando
`van_neto_medio_usd` / `prob_van_negativo` con varianza no atribuible a ningún
input. Con `correlacionar_frio_calor` no había problema práctico (su default ya
era `False`), pero se fijó explícito por el mismo criterio.

### Generador de precio consolidado en un solo flag (`modo_precio`), en vez de tres funciones paralelas

Resuelto el 2026-09-23, a pedido del feedback de Eze (tutor): existían tres
funciones `run_monte_carlo*()` con un generador de precio distinto cada una
y sin que nadie lo hubiera decidido a propósito por función —
`run_monte_carlo()` y `run_monte_carlo_antitetico()` usaban el triangular
simple (`simulate_prices`/`simulate_prices_antitetico`), mientras que
`run_monte_carlo_precio_historico()` usaba el AR(1) calibrado con datos
reales de FRED (`src/precio_estocastico.py`, ver más arriba en esta misma
sección). Consecuencia real, no hipotética: `app.py` y `src/sensibilidad.py`
quedaron en el triangular y `src/dataset_ml.py` en el AR(1) sin decisión
explícita de por medio.

**Cambio** (`src/monte_carlo.py`, sin tocar `app.py`, `src/sensibilidad.py`
ni `src/dataset_ml.py` — ver "Problemas abiertos" para ese próximo paso):

- `ParametrosMC.modo_precio: Literal["ar1", "triangular"] = "ar1"` — nuevo
  campo, default AR(1) porque es el modelo elegido (calibrado con datos
  reales, ver notas/plan_precio_historico.md). El triangular queda
  disponible como modo explícito de comparación contra el modelo naive, ya
  no por default en ningún lado.
- `run_monte_carlo()` y `run_monte_carlo_antitetico()` despachan
  internamente según `params.modo_precio` (funciones privadas
  `_despachar_precios()`/`_despachar_precios_antitetico()`) — mismo patrón
  que ya usan `capex_opex_estocastico`/`correlacionar_frio_calor`: el flag
  decide DENTRO de la función compartida, no en funciones top-level
  paralelas. Ambas aceptan ahora un `precio_params: ParametrosPrecioAR1`
  opcional (solo tiene efecto con `modo_precio="ar1"`), necesario porque
  `src/dataset_ml.py` barre el drift (`precio_params.c`) por LHS.
- `run_monte_carlo_precio_historico()` queda como **alias fino** de
  `run_monte_carlo_antitetico()` con `modo_precio="ar1"` forzado (no se
  elimina: es el único caller de `src/dataset_ml.py`, que este cambio
  explícitamente no toca todavía).

**Validación** (50 ha, 10.000 simulaciones, escenario base, semilla 42,
`capex_opex_estocastico=True` default, sobre `van_neto_usd` al año 20):

| Función | `modo_precio` | VAN medio | P(VAN<0) |
|---|---|---:|---:|
| `run_monte_carlo()` | triangular | USD 1.273.871 | 1,72% |
| `run_monte_carlo()` | ar1 (nuevo default) | USD 2.257.098 | 19,60% |
| `run_monte_carlo_antitetico()` | triangular | USD 1.279.569 | 1,64% |
| `run_monte_carlo_antitetico()` | ar1 | USD 2.244.566 | 20,50% |
| `run_monte_carlo_precio_historico()` (alias) | — | USD 2.244.566 | 20,50% |

`triangular` en ambas funciones reproduce EXACTO (mismo orden de consumo de
`rng`, código sin cambios de comportamiento) los valores ya documentados
más arriba en esta sección (1,72% para `run_monte_carlo()`, la fila
`correlacionar_frio_calor=False, semilla=42` de la tabla de robustez). El
alias `run_monte_carlo_precio_historico()` da bit-idéntico a
`run_monte_carlo_antitetico(modo_precio="ar1")`, como corresponde a un
alias sin lógica propia. Migración confirmada sin sorpresas.

**Efecto en los callers existentes, sin tocar su código**: como `"ar1"` es
ahora el default de `ParametrosMC`, `app.py` (`run_monte_carlo()`) y
`src/sensibilidad.py` (`run_monte_carlo_antitetico()`) pasan a usar AR(1)
automáticamente la próxima vez que corran — sin editar esos archivos, que
es el punto de centralizar la decisión en el dataclass. `src/dataset_ml.py`
sigue en AR(1) sin cambios (vía el alias). Falta como próximo paso (ver
"Problemas abiertos"): confirmarlo corriendo la interfaz y regenerar
Sobol/dataset/modelos si corresponde, una vez que Emilia dé el visto bueno
a este cambio en el motor.

### Fase B: CAPEX resincronizado con el plan de negocio 120 ha — VAN/P(VAN<0) provisorios, faltan antigranizo y paneles

Resuelto (parcialmente) el 2026-09-24. Emilia pasó datos confirmados del
plan de negocio vigente, base **120 ha** (reemplaza la base de 25 ha de
`data/external/capex.csv` usada hasta acá), dejando explícitamente **sin
cotizar** dos ítems que todavía no están confirmados: Red antigranizo y
Paneles solares. Ver "Problemas abiertos" (entrada nueva, arriba de todo)
para la consecuencia más importante de esto: **el VAN/P(VAN<0) de esta
fase NO son el número final para citarle a Eze.**

**`data/external/capex.csv` reescrito completo** (34 filas, ver el archivo).
Suma total: **USD 1.249.082,14** (25 de 34 ítems con `costeado=SI`; los
otros 9 siguen sin cotizar, en USD 0: Subsolado profundo, Filtros y
fertilizadores, Tuberías, Represa/cisterna, Paneles solares, Red
antigranizo, y los 3 ítems de TECNOLOGIA -- Software de gestión agrícola,
Estación meteorológica, Sitio web -- que ya estaban sin cotizar desde antes
y no se tocaron en esta fase). Por categoría:

| Categoría | Subtotal (USD) |
|---|---:|
| TIERRA | 534.713,12 |
| RIEGO | 98.000,00 |
| PLANTAS | 405.000,00 |
| MAQUINARIA | 66.500,00 |
| INFRAESTRUCTURA | 101.000,00 |
| ADMINISTRATIVOS (categoría nueva) | 40.228,76 |
| SOCIETARIOS (categoría nueva, consolida la lista larga anterior) | 3.640,26 |
| TECNOLOGIA (sin cambios, todo sin cotizar) | 0,00 |

Verificado con el usuario ANTES de escribir el archivo: mi primera suma
(USD 1.249.082,14) no coincidía con la expectativa mental de Emilia
(~USD 233.000) — se confirmó por chat que el cálculo correcto es el mío
(la estimación de 233.000 era mental, no un número ya calculado) antes de
proceder. No se inventó ningún monto para los ítems sin cotizar.

**`CAPEX_INICIAL_USD_HA` recalculado** (`src/costos.py`): USD 1.249.082,14
/ 120 ha = **USD 10.409,02/ha** (antes: USD 45.160,52/ha, sobre base 25 ha).
La caída por hectárea es real y se explica por varios factores combinados,
no solo la superficie: precio de tierra más bajo (USD 3.500/ha vs. 6.000
antes), y sobre todo la densidad de plantación mucho más realista (ver
abajo) — antes el costo de plantas por sí solo eran USD 13.500/ha (a 1.500
plantas/ha), ahora son USD 3.375/ha (a 375 plantas/ha). El comentario en el
código deja explícito que **este número VA A SUBIR** cuando se confirmen
antigranizo y paneles.

**CAPEX estocástico (Fase 1, `CAPEX_RIEGO_*`/`CAPEX_POZO_*`) retirado por
completo** — decisión tomada con Emilia por chat antes de tocar código.
Pozo de agua (18.000) y Bombas y tablero eléctrico (80.000) ahora tienen
precio FIJO real confirmado, ya adentro de `capex_inicial` — dejar esas
triangulares activas hubiera duplicado ese costo. Se retiró también
`CAPEX_RIEGO_*` (no solo pozo): esa triangular vieja (USD 70.000-87.500 a
25 ha) era un estimado de mercado para "tuberías+goteros+filtros+
fertirriego+**bombeo**" combinado, sin desagregar — como bombeo ya tiene
precio fijo aparte, dejar el rango viejo intacto hubiera dejado un doble
conteo parcial. `simulate_capex_extra()`/`simulate_capex_extra_antitetico()`
en `src/monte_carlo.py` devuelven cero incondicionalmente ahora (se
mantienen las funciones, no se eliminan, para no romper la firma de
`run_monte_carlo()` ni la columna `capex_extra_estocastico_usd`).
**Confirmación explícita pedida por Emilia: el componente estocástico de
CAPEX queda VACÍO** — lo único que sigue variando entre simulaciones (con
`capex_opex_estocastico=True`, el default) es el multiplicador de OPEX
(`OPEX_VARIACION_PCT = 0.15`). Pendiente para más adelante: cotización de
tuberías/filtros/fertirriego que excluya explícitamente el bombeo, para
eventualmente reintroducir estocasticidad ahí.

**Con la misma semilla, los resultados ya NO son comparables con los de
antes de este commit.** Además del cambio de CAPEX en sí,
`simulate_capex_extra()`/`simulate_capex_extra_antitetico()` dejaron de
consumir números del `rng` (antes sorteaban las triangulares de riego y pozo;
ahora devuelven ceros sin tocarlo). Todo lo que se sortea después en
`run_monte_carlo()`/`run_monte_carlo_antitetico()` (el multiplicador de OPEX)
sale de otra parte del stream, así que `semilla=42` hoy no reproduce ninguna
corrida guardada de antes de Fase B -- ni siquiera aislando el efecto del
CAPEX. Cualquier comparación antes/después tiene que re-correr ambos lados
con el código actual (como la tabla de abajo) y no contra outputs viejos.

**`CAPEX_INICIAL_USD_HA` guardado como cociente exacto** (`1_249_082.14 /
120` = 10.409,0178…), no redondeado a 10_409.02: con el valor redondeado,
120 ha reconstruían USD 1.249.082,40 (USD 0,26 de más respecto del CSV).
Verificado que `CAPEX_INICIAL_USD_HA * 120 == 1_249_082.14` en float. La
fila de Pozo de agua de `capex.csv` quedó con `cantidad=1`,
`precio_unit_usd=18000` (monto global confirmado, sin desglose por
perforación) para que cantidad × precio = total como en el resto de las
filas. Detectado en revisión manual del commit (el informe del
`/code-review ultra` de Fase B no se pudo recuperar).

**Densidad de plantación verificada**: (41.400 hembra + 3.600 macho) / 120
ha = **375 plantas/ha** (spacing implícito ~5,16 m × 5,16 m). Dentro del
rango típico de plantaciones modernas de pistacho de alta densidad
(literatura agronómica: ~200-400 plantas/ha según sistema de conducción;
huertos tradicionales más bajos, sistemas súper-intensivos más altos). Es
una mejora fuerte respecto de la base vieja de 25 ha, que implicaba ~1.500
plantas/ha (spacing ~2,58 m × 2,58 m) — una densidad implausible para un
árbol de la copa que alcanza el pistacho, ya señalada como sospechosa en
"Problemas abiertos" (sección de parámetros sin soporte bibliográfico). La
proporción macho:hembra se mantiene en ~8,7% (3.600/41.400), consistente
con el ~8-10% de polinizadores ya documentado.

**Comparación antes/después** (120 ha, 10.000 simulaciones, escenario
base, `modo_precio="ar1"`, semilla 42, `capex_opex_estocastico=True`
default; "antes" usa el `CAPEX_INICIAL_USD_HA` viejo pero SIN el
mecanismo de CAPEX estocástico riego/pozo, que ya está retirado del código
-- la comparación aísla el efecto del recálculo de CAPEX fijo, no el del
retiro del estocástico, que es una fuente de variabilidad mucho más chica
en comparación):

| | CAPEX_INICIAL_USD_HA | CAPEX inicial total (120ha) | VAN medio | P(VAN<0) |
|---|---:|---:|---:|---:|
| ANTES | USD 45.160,52 | USD 5.419.262 | USD 5.951.174 | 16,42% |
| DESPUÉS | USD 10.409,02 | USD 1.249.082 | USD 10.121.354 | 1,14% |

El VAN medio sube ~USD 4,17M y `P(VAN<0)` cae ~15,3 puntos porcentuales —
un movimiento fuerte, como se esperaba, porque el CAPEX fijo bajó a menos
de un cuarto. **Este resultado es PROVISORIO**: el CAPEX todavía no incluye
antigranizo ni paneles solares (ver "Problemas abiertos"), así que
`P(VAN<0)=1,14%` está subestimado y no debe citarse como número final.

**Quedó pendiente, sin tocar en esta fase** (instrucción explícita: no
tocar `sensibilidad.py` ni `dataset_ml.py` todavía):
- `data/processed/dataset_ml_{train,test}.parquet` y
  `sobol_indices*.parquet` se generaron con el `CAPEX_INICIAL_USD_HA` viejo
  (45.160,52/ha, base 25 ha) y con el mecanismo de CAPEX estocástico
  riego/pozo que ya no existe en el código — están **desactualizados**
  respecto al `capex.csv`/`costos.py` de esta fase. No se regeneraron.
- `data/external/README.md` sigue diciendo "Superficie base: 25 ha" y
  "Total de CAPEX de referencia: USD 1.129.013,12" en su sección
  "Decisiones ya tomadas" — ambas ahora obsoletas, no se actualizó ese
  archivo en esta fase (no estaba en el alcance pedido).
- La auditoría de linealidad de CAPEX vs. hectáreas ("Problemas abiertos",
  entrada de 2026-08-30) quedó con una nota de que está desactualizada,
  sin rehacerla -- pero vale anotar que el problema de fondo que esa
  auditoría describe se agravó, no se resolvió: las dos categorías nuevas
  (ADMINISTRATIVOS: Acta de Constatación + Rodados; SOCIETARIOS:
  constitución de la SAS + gastos notariales, USD 43.869,02 combinados) son
  costos de una sola vez, evidentemente NO proporcionales a la superficie
  (constituir la SAS no cuesta más en una finca de 120 ha que en una de
  25), y quedaron adentro del mismo `CAPEX_INICIAL_USD_HA` que escala
  linealmente con `hectareas` -- por diseño de `ParametrosCostos`
  (`hectareas: float = 50.0` sigue siendo el default, sin relación con la
  base de 120 ha usada para calibrar el CSV). A `hectareas=50` (el default
  del motor), esos costos de una sola vez se subestiman a menos de la
  mitad de su valor real; a `hectareas=300` se sextuplican sin sentido.
  Detectado por `/code-review ultra`, no corregido en esta fase (requiere
  la misma separación fijo/lineal/escala que ya pide la auditoría vieja).
- `data/external/capex_estimaciones_web.csv` quedó huérfano: ya no lo
  consume ningún código (era la fuente de `CAPEX_RIEGO_*`/`CAPEX_POZO_*`,
  ambos retirados). Sigue siendo útil como referencia histórica (documentado
  en `data/external/README.md`), no se borró.

### Fase C: motor sincronizado con el modelo financiero v2 (Excel) — rama `sync-modelo-v2`

Hecho el 2026-11-04. Fuente única de costos:
`data/referencia/Modelo financiero - Pistacho Mendoza v2.xlsx`, exportado a
`data/modelo_v2/` por `scripts/importar_modelo_v2.py` (el motor lee los
CSV, nunca el .xlsx). `data/external/` pasó a `data/historico/` sin cambios.

- **Costos** (`src/costos.py`, reescrito): CAPEX USD 2.224.279 a 120 ha
  (+975.197 respecto de Fase B: riego por goteo, sistema solar, subsolado,
  tutores, reservorio), con escala por ha / por planta / ROUNDUP de
  sistemas solares, amortización por vida útil, personal con dotación y
  salarios reales de la hoja Personal, OPEX con etapa y rampa de
  fertilización años 1-6, maquila 0,40 USD/kg, IIBB 2% de ventas,
  Ganancias 25% sin traslado de quebrantos y valor residual de la tierra
  en el año 20. Sin servicio de deuda (proyecto sin financiamiento). Esto
  también resuelve la separación fijo/escala que pedía la auditoría de
  escalado lineal de Fase B.
- **Tasa**: 14,23% real por defecto (hoja Tasa: CAPM + riesgo país,
  17,09% nominal, Fisher con 2,5%). Flujos en USD constantes 2026.
- **Precio**: AR(1) reestimado sobre FRED WPU01190106 deflactado por CPI-U
  (CPIAUCNS, sin ajuste estacional, deflactado mes a mes antes de
  anualizar): phi −0,2654 → −0,2175, sigma_eps 0,1374 → 0,1409, drift real
  −0,0015 (≈0). Se aplica como desvío log alrededor de la trayectoria base
  del Excel. Tres decisiones a defender:
  - **phi no es significativo** (p = 0,22 con n = 34; en la serie nominal
    era p = 0,13). Se mantiene igual que antes por el mismo argumento de
    `notas/plan_precio_historico.md`: con N chico la falta de significancia
    no descarta la autocorrelación, y un phi negativo de esta magnitud pesa
    por composición a 20 años. Con phi = 0 la varianza del desvío al año 20
    sería ~0,40 en vez de 0,27 (phi < 0 amortigua la acumulación), así que
    fijarlo en 0 no es la opción conservadora "neutral": cambia el ancho de
    la distribución del VAN. Pendiente para la tesis: correr la sensibilidad
    del VAN a phi = 0 como análisis de robustez.
  - **CPI de octubre de 2025 interpolado.** El BLS no publicó el CPI-U de
    oct-2025 (cierre del gobierno federal de EE.UU.). `deflactar_por_cpi()`
    completa huecos internos por interpolación lineal en log(CPI) entre
    sep-2025 y nov-2025 (equivale a la media geométrica). El índice de
    pistacho sí tiene dato en oct-2025 y sin esto no se podía deflactar ese
    mes; no se extrapola fuera del rango del CPI.
  - **Criterio de valor esperado.** La trayectoria del Excel es la MEDIA
    del precio simulado, no la mediana: al desvío d_t se le resta
    Var[d_t]/2, con Var[d_t] = sigma² / (1−phi)² · Σ_{j≤t} (1−phi^j)²
    (forma cerrada de la varianza acumulada del AR(1) sobre retornos,
    `varianza_desvio_log()`), de modo que E[exp(d_t − Var/2)] = 1 en cada
    año. `tests/test_precio.py` lo verifica (±1% con 10.000 simulaciones
    antitéticas). Consecuencia: la mediana del precio queda por debajo de
    la trayectoria (factor exp(−Var/2): −1% en el año 1, −13% en el 20).
    Motivo: el Excel es un pronóstico puntual que se usa para el VAN
    determinístico; para que E[VAN] de Monte Carlo sea comparable con ese
    VAN, el precio esperado tiene que coincidir con el del Excel. Sin la
    corrección, el VAN medio del base daba +0,25 M contra −0,24 M del Excel.
- **VAN medio de Monte Carlo vs. determinístico** (10.000 simulaciones,
  tasa 14,23%, después de la corrección de convexidad): base −205.034
  contra −240.830 (+35.797). Descomposición: +30.919 por el momento de la
  vecería (el Excel tiene años bajo la meseta en 13, 14, 16, 17 y 18 y
  los dos mejores, 1,0, al final, en 19 y 20; la meseta reparte la misma
  producción total sin descontar pero adelanta kilos, y eso da más VAN
  descontado), −13.293 por la convexidad de Ganancias (max(0, EBIT) sin
  traslado de quebrantos: los años con pérdida no devuelven impuesto, así
  que la varianza baja la media del flujo), y +18.170 de residuo
  compatible con ruido de muestreo (IC95% ±39.154). Pesimista y
  optimista: misma estructura (+21k/−15k y +39k/−8k).
- **Rendimiento**: curva de Monte Carlo con primera cosecha en el año 7,
  rampa del Excel años 7-11 y meseta 0,8667 desde el año 12; vecería
  normalizada a media 1 (sin esto los años malos se contaban dos veces).
- **Modo determinístico** (`ParametrosMC.deterministico=True`): reproduce
  el Excel exacto — VAN −240.830,30 y TIR real 13,5699%.
  `tests/test_consistencia_excel.py` lo verifica (tolerancia 1%).
- **Bug corregido** en `_tir_vectorizada()`: filas divergentes quedaban en
  el límite del clip (TIR = 1000%) marcadas como convergidas.
- **Rangos de Sobol y dataset**: tasa 10-18%, hectáreas 60-180.

**Derivados regenerados** (2026-11-04, después de la corrección de
convexidad del precio y del drift simétrico ±1,25% en el dataset; Sobol
con n_base=128 y 1.000 simulaciones por evaluación, dataset 800+200 puntos
LHS por escenario):

Sobol, índice total ST (ranking igual en los tres escenarios y en las dos
métricas: tasa > hectáreas > capex_extra_pct > resto ≈ 0). *Superado: esta
corrida es con el precio sobre retornos y sin drift ni nivel de precio en
Sobol; ver "Especificación del precio" más abajo para la vigente*:

| Parámetro | VAN medio pes. / base / opt. | P(VAN<0) pes. / base / opt. |
|---|---|---|
| tasa_descuento | 0,762 / 0,924 / 0,802 | 0,864 / 0,889 / 0,881 |
| hectareas | 0,241 / 0,092 / 0,206 | 0,090 / 0,092 / 0,105 |
| capex_extra_pct | 0,096 / 0,042 / 0,017 | 0,038 / 0,033 / 0,036 |
| p_bajo_si_alto | 0,000 / 0,000 / 0,000 | 0,001 / 0,000 / 0,000 |
| precision_factor_frio/calor | 0,000 | 0,000 |

Antes (tasa 5-12%, 50-100 ha, motor previo a la Fase C), la tasa daba
ST 0,83-0,93 sobre el VAN medio y 0,92-0,94 sobre P(VAN<0); hectáreas
pesaba 0 en riesgo y ahora pesa ~0,09 (con costos fijos y un sistema solar
cada 50 ha, la superficie ya no escala todo en proporción).

**La vecería pesa ~0 también en el Sobol de riesgo.** No es un artefacto
de Sobol: a 120 ha, escenario base y 10.000 simulaciones, pasar
`p_bajo_si_alto` de 0,5 a 0,8 cambia el desvío del VAN en 0,3% y
P(VAN<0) en 0,1 punto; apagar la vecería del todo lo baja menos de 1%. Con
media 1, la vecería es una alternancia año a año que se cancela dentro de
los 14 años productivos; la dispersión del VAN la domina el precio (con
sigma_eps ≈ 0 el desvío del VAN cae de 2,0 M a 0,43 M). Si la tesis quiere
que la vecería tenga peso, tendría que modelarse como un shock persistente
(p. ej. falla de cuaje de varios años), no como alternancia.

Surrogates (R² en test, LHS independiente):

| Target | RF antes | RF después | LightGBM antes | LightGBM después |
|---|---|---|---|---|
| `van_neto_medio_usd` | 0,9861 | 0,9862 | 0,9926 | 0,9943 |
| `prob_van_negativo` | 0,9913 | 0,9834 | 0,9953 | 0,9929 |

P(VAN<0) del escenario base a 120 ha y 14,23% real: **61,8%** (10.000
simulaciones, OPEX estocástico activado; VAN medio −205.034, mediana
−561.744).

#### Dos capas de incertidumbre: supuestos (Sobol) y riesgo intrínseco (descomposición por fuente)

La tesis separa dos preguntas que no hay que mezclar:

1. **Incertidumbre de supuestos** (Sobol, `src/sensibilidad.py`): valores
   que hoy no se conocen con precisión pero que en un proyecto concreto son
   UNO solo (tasa de descuento, hectáreas, recargo de CAPEX, drift y nivel
   del precio, parámetros de la vecería y del ruido climático). Sobol barre
   esos valores y mide cuánto mueven el VAN medio o P(VAN<0).
2. **Riesgo intrínseco** (`scripts/descomponer_varianza.py`): con los
   supuestos FIJOS en su valor por defecto, la dispersión del VAN que
   produce el azar dentro de la simulación (precio año a año, clima,
   vecería, falla de plantas, desvío del OPEX). No se reduce estudiando
   más: es la variabilidad que el proyecto va a enfrentar igual.

Método de la capa 2: escenario base, 10.000 simulaciones antitéticas,
semilla 42. Una corrida con todo activo, una apagando cada fuente ("sin X",
la fuente fijada en su valor esperado) y una dejando solo esa fuente
("solo X"). `ParametrosMC.fuentes_fijas` hace los sorteos igual y después
los pisa por su media, así que las fuentes activas reciben los mismos
números en todas las corridas: las diferencias son efecto de la fuente, no
ruido de muestreo. Fracción al quitar = 1 − Var(sin X)/Var(todo), incluye
interacciones, análoga a un ST; fracción sola = Var(solo X)/Var(todo),
análoga a un S1. IC95% por bootstrap sobre los pares antitéticos. Salida en
`outputs/descomposicion_varianza_base_{corridas,fracciones}.csv` (precio en
niveles, el default) y `..._base_precio_retornos_*.csv` (estrés).

| Corrida | Niveles (principal): desvío / P(VAN<0) | Retornos (estrés): desvío / P(VAN<0) |
|---|---:|---:|
| Todo activo | 1.064.662 / 62,2% | 2.037.177 / 61,8% |
| Sin precio | 464.042 / 67,5% | 464.042 / 67,5% |
| Sin clima (frío y calor) | 1.039.339 / 61,9% | 2.026.851 / 61,8% |
| Sin vecería | 1.048.160 / 62,3% | 2.026.665 / 61,8% |
| Sin plantas | 1.014.896 / 62,6% | 2.003.129 / 61,9% |
| Sin OPEX | 1.047.860 / 62,1% | 2.026.626 / 62,0% |
| Todo fijo | 0 / 100% | 0 / 100% |

VAN medio con todo activo: −221.514 (niveles) y −215.542 (retornos).

| Fuente | Niveles: al quitar (IC95%) | Niveles: sola | Retornos: al quitar (IC95%) | Retornos: sola |
|---|---|---|---|---|
| Precio | 81,0% (80,0–82,0) | 79,9% | 94,8% (94,5–95,1) | 93,6% |
| Plantas | 9,1% (7,8–10,6) | 8,3% | 3,3% (2,3–4,3) | 2,3% |
| Clima | 4,7% (3,6–5,8) | 5,1% | 1,0% (0,1–1,9) | 1,4% |
| OPEX | 3,1% (2,2–4,0) | 3,0% | 1,0% (0,6–1,5) | 0,8% |
| Vecería | 3,1% (2,1–4,0) | 2,7% | 1,0% (0,3–1,7) | 0,7% |

Lectura:

- **El precio explica ~80% de la varianza del VAN** con la especificación
  principal (95% con la de estrés). Sin precio estocástico el desvío cae
  de 1,06 M a 0,46 M. Las cuatro fuentes restantes son casi aditivas entre
  ellas (la suma de sus "solo X" coincide con la varianza que queda sin
  precio); la interacción con el precio (rendimiento × precio, Ganancias
  convexa) es del orden del 1%. Con niveles pesan más en proporción porque
  la varianza total es la mitad, no porque crezcan en términos absolutos:
  las corridas "solo X" de rendimiento y OPEX son idénticas en las dos
  especificaciones.
- **La falla de plantas pesa el triple que la vecería** aunque su desvío
  por año es menor: es un shock PERSISTENTE (un valor para toda la vida
  del cultivo), mientras que la vecería alterna y se cancela dentro de los
  14 años productivos. Es la misma conclusión que el Sobol de riesgo
  (vecería ≈ 0): no es un problema de rango, es la estructura del modelo.
- **P(VAN<0) no es una medida de varianza.** Con VAN medio negativo, sacar
  dispersión SUBE la probabilidad de pérdida (sin precio: 67,5%; todo
  fijo: 100%). Por eso la descomposición se hace sobre la varianza y
  P(VAN<0) se reporta solo como descripción de cada corrida.
- **El ~5% del clima es en parte por construcción**: la normalización del
  rendimiento ideal hace que el clima no pueda mover la media, solo la
  dispersión. Su efecto de nivel se evalúa con el escenario de estrés
  climático (ver esa sección): con la tendencia extrema la fracción solo
  sube a 8%, pero el VAN medio cae ~487k.
- **Control**: la corrida "todo fijo" da −209.911, que es el VAN
  determinístico del Excel (−240.830) más el efecto del momento de la
  vecería (+30.919) ya medido en la sección anterior. Cierra exacto.

#### Especificación del precio: AR(1) en niveles como principal (decisión 2026-11-04)

**Decisión:** la especificación principal del precio es el AR(1) en
niveles (phi = 0,839). El AR(1) sobre retornos queda como escenario de
estrés (`precio_retornos_estres()` en `src/precio_estocastico.py`, opción
"estrés" en la app). Las dos usan sigma_eps = 0,1409 y tienen media igual a
la trayectoria base (corrección de convexidad con la varianza cerrada de
cada una).

- **Niveles** (principal): AR(1) del desvío log respecto de la trayectoria
  del Excel, x_t = phi·x_(t−1) + sigma·Z_t, x_0 = 0, phi = 0,839
  (`PHI_NIVELES`, OLS sobre log del precio real 1991-2026 con constante y
  tendencia, EE 0,106, semivida ~4 años; sin tendencia da 0,876). El drift
  `c` desplaza la senda a la que revierte (c·t) y `nivel_mult` la escala
  entera.
- **Retornos** (estrés): ARIMA(1,1,0), phi = −0,217 (`PHI_RETORNOS`). El
  desvío respecto de la trayectoria no revierte: la varianza crece con el
  horizonte.

**Criterio de elección.** Las dos especificaciones son indistinguibles por
test de raíz unitaria: el ADF sobre el log del precio real no rechaza raíz
unitaria (p = 0,55 con constante, 0,82 con tendencia), pero con 36 años de
datos anuales tampoco tiene potencia para rechazarla frente a un AR(1)
estacionario con phi ≈ 0,84. Como los datos no deciden, se elige por
**plausibilidad frente al rango histórico**: la dispersión estacionaria de
niveles coincide con la que la serie mostró en 36 años, mientras que la de
retornos la duplica en el año 20 (tabla de abajo). La de retornos sigue
siendo útil como estrés: representa un mercado que cambia de nivel en
forma permanente.

**Plausibilidad del precio simulado** (base, 10.000 antitéticas, USD/kg):

| Especificación | Año 7 P5 / P50 / P95 | Año 12 P5 / P50 / P95 | Año 20 P5 / P50 / P95 | P95/P5 año 20 |
|---|---|---|---|---|
| Niveles (principal) | 5,13 / 7,76 / 11,74 | 6,32 / 9,67 / 14,82 | 7,20 / 11,12 / 17,17 | 2,38 |
| Retornos (estrés) | 4,52 / 7,61 / 12,81 | 4,65 / 9,20 / 18,20 | 4,22 / 10,03 / 23,86 | 5,66 |
| Niveles, plano 10,04 | 6,43 / 9,73 / 14,73 | 6,34 / 9,71 / 14,87 | 6,29 / 9,70 / 14,98 | 2,38 |

Serie FRED WPU01190106 deflactada por CPI-U, anual 1991-2026 (índice, no
USD/kg, así que se compara en términos relativos): máximo/mínimo de toda
la serie 2,95 (mínimo 1996, máximo 2014); P5-P95 del nivel respecto de su
media 0,66-1,61 (cociente 2,44); desvío del log del nivel 0,28 (0,23 sin
tendencia); máximo/mínimo en ventanas de 14 años: mediana 1,96 (1,50-2,66).

- Con **niveles**, la dispersión estacionaria (desvío log 0,26, P95/P5 ≈
  2,4) coincide con la histórica (0,23-0,28 y 2,44).
- Con **retornos**, la dispersión entre escenarios en el año 20 (P95/P5 =
  5,7, desvío log 0,52) duplica la que la serie mostró en 36 años (2,95
  entre su mínimo y su máximo; desvío log 0,28). El P95 del año 20 (23,9
  USD/kg) es el doble de la trayectoria.
- Dentro de cada trayectoria simulada (máximo/mínimo en los años 7-20),
  las dos especificaciones dan algo parecido a la historia (mediana 1,89
  niveles, 1,81 retornos, contra 1,96 histórico): la diferencia no está en
  cuánto oscila el precio, sino en que con retornos el nivel se aleja de la
  trayectoria y no vuelve.
- Salvedad: la comparación asume que la dispersión histórica en el tiempo
  representa la dispersión entre escenarios futuros, y la serie tiene solo
  36 años de un mercado angosto (con años sin dato rellenados hacia
  adelante).

**Monte Carlo por escenario** (10.000 simulaciones, `run_monte_carlo`,
120 ha, 14,23% real, OPEX estocástico; `outputs/tabla_mc_escenarios.csv`):

| Escenario | Precio | VAN determinístico | VAN medio (IC95%) | P10 / P50 / P90 | Desvío | P(VAN<0) | TIR mediana |
|---|---|---:|---:|---|---:|---:|---:|
| Pesimista | Niveles | −1.501.858 | −1.486.907 (±15.646) | −2.447.751 / −1.556.661 / −439.028 | 798.249 | **95,6%** | 9,15% |
| Pesimista | Retornos | −1.501.858 | −1.481.896 (±29.629) | −3.128.807 / −1.741.256 / 501.354 | 1.511.699 | 85,3% | 8,34% |
| Base | Niveles | −240.830 | −216.067 (±20.700) | −1.475.633 / −314.293 / 1.188.499 | 1.056.121 | **62,4%** | 13,36% |
| Base | Retornos | −240.830 | −205.034 (±39.446) | −2.369.385 / −561.744 / 2.433.830 | 2.012.572 | 61,8% | 12,62% |
| Optimista | Niveles | 1.257.393 | 1.295.282 (±26.839) | −332.706 / 1.172.140 / 3.118.869 | 1.369.336 | **16,7%** | 17,03% |
| Optimista | Retornos | 1.257.393 | 1.312.062 (±51.246) | −1.495.845 / 836.447 / 4.736.011 | 2.614.614 | 34,5% | 16,32% |

- El VAN medio casi no depende de la especificación (las dos tienen la
  misma media de precio); el desvío se reduce a la mitad con niveles.
- **P(VAN<0) del base casi no cambia** (62,4% contra 61,8%) porque su VAN
  medio está cerca de cero: ahí la probabilidad la fija la media, no el
  ancho. **En los extremos sí cambia mucho**: con menos dispersión, el
  pesimista queda casi seguro en pérdida (95,6% contra 85,3%) y el
  optimista casi seguro en ganancia (16,7% contra 34,5%).
- La TIR mediana sube con niveles (13,4% contra 12,6% en el base) porque
  con retornos la mediana del precio cae más por debajo de la media
  (corrección de convexidad mayor).

**Sensibilidad al nivel de precio** (base, precio en niveles, 10.000
antitéticas; `scripts/descomponer_varianza.py base 10000
{niveles,niveles_plano,niveles_plano_8}`):

| Trayectoria de precio | VAN medio | Desvío del VAN | P(VAN<0) | Fracción del precio al quitar (IC95%) |
|---|---:|---:|---:|---|
| Excel (8 → 11,5 USD/kg, +44% real) | −221.514 | 1.064.662 | 62,2% | 81,0% (80,0–82,0) |
| Plana en 10,04 (promedio años 7-20) | −108.281 | 1.089.183 | 57,9% | 81,0% (80,0–82,0) |
| Plana en 8,00 (año 7, sin suba real) | −1.123.492 | 878.834 | 89,5% | 80,0% (79,0–81,0) |

- La trayectoria del Excel sube 44% real (8 → 11,5 USD/kg entre los años
  7 y 20, ~2,8% anual), contra un drift real estimado de −0,15% anual en
  la serie.
- Con el mismo precio promedio pero sin pendiente (plana en 10,04) el VAN
  mejora +113.000: adelanta precio a los años de menos descuento.
- **Sin la suba real** (plana en 8,00) el VAN medio cae a −1,12 M y
  P(VAN<0) sube a 89,5%. El resultado del proyecto depende mucho más del
  supuesto de suba real del precio que de cómo se modele el ruido alrededor
  de ella. Por eso el nivel de la trayectoria entra a Sobol como
  `precio_nivel_mult` (0,8-1,2, ver abajo).

**Derivados regenerados con la especificación en niveles** (2026-11-04):

Sobol con 8 variables (suma `precio_drift_anual` ±1,25% y
`precio_nivel_mult` 0,8-1,2; n_base=128, 1.280 evaluaciones por escenario,
1.000 simulaciones cada una). Índice total ST (IC bootstrap entre
paréntesis para las tres primeras):

| Parámetro | VAN medio pes. / base / opt. | P(VAN<0) pes. / base / opt. |
|---|---|---|
| tasa_descuento | 0,42 (±0,13) / 0,56 (±0,18) / 0,56 (±0,18) | 0,72 (±0,31) / 0,60 (±0,16) / 0,56 (±0,15) |
| precio_nivel_mult | 0,37 (±0,15) / 0,33 (±0,13) / 0,26 (±0,10) | 0,52 (±0,25) / 0,22 (±0,07) / 0,25 (±0,07) |
| precio_drift_anual | 0,21 (±0,07) / 0,18 (±0,06) / 0,14 (±0,05) | 0,31 (±0,16) / 0,17 (±0,05) / 0,15 (±0,05) |
| hectareas | 0,15 / 0,08 / 0,18 | 0,10 / 0,06 / 0,08 |
| capex_extra_pct | 0,05 / 0,03 / 0,01 | 0,04 / 0,02 / 0,02 |
| p_bajo_si_alto, precision_factor_frio/calor | 0,00 | 0,00 |

- **Ranking**: tasa > nivel del precio > drift del precio > hectáreas >
  CAPEX > resto ≈ 0, igual en los tres escenarios y en las dos métricas.
  La tasa sigue primera, pero con mucho menos peso que antes (0,42-0,56
  contra 0,76-0,92): el precio, que antes entraba solo por escenario,
  ahora suma ST ≈ 0,4-0,6 entre nivel y drift.
- En el pesimista, tasa y nivel del precio tienen IC que se superponen
  (sobre todo en P(VAN<0), donde muchos puntos dan probabilidad cerca de 1
  y el índice se vuelve ruidoso): con n_base=128 no se puede afirmar cuál
  de los dos pesa más en ese escenario.
- La suma de los ST pasa de 1 (≈1,2-1,7): hay interacción, sobre todo
  tasa × precio (el VAN es el ingreso descontado, producto de las dos).
- Comparación con la especificación de retornos y drift en Sobol pero sin
  nivel de precio (7 variables, `data/processed/sobol_indices*_spec_retornos.parquet`):
  tasa 0,64-0,81 / drift 0,12-0,21 sobre el VAN medio. El drift pesa lo
  mismo con las dos especificaciones; lo que baja la tasa es sumar el nivel
  del precio.

Surrogates (R² en test, LHS independiente; el dataset suma
`precio_nivel_mult` como feature):

| Target | RF antes | RF después | LightGBM antes | LightGBM después |
|---|---|---|---|---|
| `van_neto_medio_usd` | 0,9862 | 0,9743 | 0,9943 | 0,9898 |
| `prob_van_negativo` | 0,9834 | 0,9681 | 0,9929 | 0,9843 |

"Antes" es el dataset con precio sobre retornos y sin nivel de precio. La
caída es esperable: una dimensión más con los mismos 2.400 puntos, y un
target de riesgo que satura cerca de 1 en el pesimista. LightGBM sigue
arriba de 0,98 en las dos. Las importancias de RF ordenan igual que Sobol
(escenario, tasa, nivel del precio, hectáreas, drift).

P(VAN<0) del escenario base a 120 ha y 14,23% real con la especificación
principal: **62,4%** (10.000 simulaciones, `run_monte_carlo`; VAN medio
−216.067, mediana −314.293).

### Traslado de quebrantos impositivos: implementado, apagado por defecto (rama `quebrantos`, 2026-11-05)

> **Superado el 2026-11-09:** el traslado de quebrantos pasó a ser el caso
> base (default encendido). Ver la sección siguiente. Lo de abajo queda
> como registro de la primera implementación.

El Excel v2 agregó el traslado de quebrantos (Supuestos bloque 7: B64
interruptor 0/1, B65 plazo de 5 años; hoja Quebrantos con lógica FIFO y
vencimiento; Flujo!32 se resta del EBIT antes de Ganancias). El motor lo
replica con `ParametrosCostos(quebrantos=False, quebrantos_anios=5)` y
`quebrantos_utilizados()` en `src/costos.py`. En Monte Carlo se calcula por
simulación: cada trayectoria tiene su propia secuencia de pérdidas y
ganancias y, por lo tanto, su propio saldo de quebrantos. La app tiene una
casilla "Traslado de quebrantos (5 años)" en el sidebar, apagada por defecto.

Determinístico (escenario base, 120 ha), igual al Excel en las dos
posiciones del interruptor:

| | VAN | TIR real | Quebrantos usados |
|---|---|---|---|
| Sin quebrantos | −240.830,30 | 13,5699% | — |
| Con quebrantos | −67.346,0 | 14,0464% | 472k (año 8), 1.524k (año 9), 268k (año 10) |

Con el interruptor encendido, las pérdidas de los años 1-2 y ~21k de la del
año 3 vencen sin usarse.

Monte Carlo, escenario base, 120 ha, 14,23% real, AR(1) en niveles,
10.000 simulaciones (`run_monte_carlo`, semilla 42, mismas trayectorias en
las dos corridas):

| | VAN medio (EE) | Mediana | P(VAN<0) (EE) | TIR mediana |
|---|---|---|---|---|
| Sin quebrantos | −216.067 (10.561) | −314.293 | 62,4% (0,5) | 13,36% |
| Con quebrantos | −44.421 (10.697) | −141.529 | 55,7% (0,5) | 13,84% |

Todas las simulaciones usan quebrantos (media 2,25 M USD por simulación).

**Decisión (vigente hasta el 2026-11-09):** Sobol (`src/sensibilidad.py`), el dataset de ML
(`src/dataset_ml.py`) y la descomposición de varianza siguen **sin
quebrantos**: es el default prudente del Excel (B64 = 0) hasta validarlo con
el contador. Si se activa, hay que regenerar Sobol, dataset y surrogates. La
pestaña Sobol de la app avisa cuando la casilla está activada.

### Caso base fiscal: quebrantos activos y activación del OPEX pre-productivo como sensibilidad (rama `caso-base-fiscal`, 2026-11-09)

Excel v2 actualizado (`data/referencia/`, copiado de "Modelo financiero -
Pistacho Mendoza v2 (3).xlsx"):

- **Caso base con quebrantos activos:** Supuestos!B64 = 1.
- **Nueva sensibilidad:** Supuestos!B66 "Activar OPEX pre-productivo como
  costo de implantación" (0/1, por defecto 0) y B67 vida útil = 20 años
  desde la primera cosecha (criterio RT 22 / NIC 16; tratamiento en
  Ganancias a confirmar con el contador).
- **Tres filas nuevas al final de Flujo:**
  - 33: OPEX pre-productivo activado = OPEX de los años 1..B8 (B8 = 6).
  - 34: amortización del costo de implantación = total activado / 20, en
    los años 7..26. Dentro del horizonte solo caen los años 7-20, así que
    6/20 del total activado nunca se deducen.
  - 35: base imponible = EBIT + 33 − 34.
- **Ganancias (Flujo!21) y la hoja Quebrantos** ahora se calculan sobre la
  base imponible (fila 35), no sobre el EBIT. La caja solo cambia vía
  Ganancias.

**Implementación:**

- **Importador:** exporta `activar_opex_pre` y `vida_util_implantacion` a
  `supuestos.csv` y las filas 33-35 a `referencia_flujo.csv`. Ahora
  verifica la etiqueta de la columna A de todas las filas de Flujo que lee,
  no solo de algunas.
- **Motor** (`src/costos.py`):
  - `ParametrosCostos(quebrantos=True, activar_opex_pre=False,
    vida_util_implantacion=20)`.
  - `opex_pre_activado()` arma las filas 33-34.
  - `flujo_caja_neto()` pasa la base imponible a `quebrantos_utilizados()` y
    a Ganancias.
  - En Monte Carlo el total activado es el OPEX pre-productivo de cada
    simulación.
  - Columnas nuevas en el resultado: `opex_pre_activado_usd`,
    `amortizacion_implantacion_usd` y `base_imponible_usd`.
- **App:** la casilla "Traslado de quebrantos (5 años)" está activada por
  defecto, y hay una casilla nueva "Activar OPEX pre-productivo (20 años)",
  apagada.

Determinístico (escenario base, 120 ha). El motor es igual al Excel en las
cuatro combinaciones, con VAN y TIR al centavo y las filas 21 y 32-35 año
por año. Se verificó recalculando el Excel con la librería `formulas` en
cada posición de B64 y B66:

| Quebrantos | Activación | VAN | TIR real | Quebrantos usados |
|---|---|---|---|---|
| sí | no (**caso base**) | −67.345,99 | 14,0464% | 472k (año 8), 1.524k (año 9), 268k (año 10) |
| no | no | −240.830,30 | 13,5699% | — |
| no | sí | −176.116,21 | 13,7505% | — |
| sí | sí | −117.716,31 | 13,9099% | 358k (año 8), 364k (año 9) |

Monte Carlo, escenario base: 120 ha, tasa real 14,23%, precio AR(1) en
niveles, 10.000 simulaciones (`run_monte_carlo`, semilla 42, las mismas
trayectorias en las cuatro corridas):

| Quebrantos | Activación | VAN medio (EE) | Mediana | P(VAN<0) | TIR mediana |
|---|---|---|---|---|---|
| sí | no (**caso base**) | −44.421 (10.697) | −141.529 | 55,7% | 13,84% |
| no | no | −216.067 (10.561) | −314.293 | 62,4% | 13,36% |
| no | sí | −150.325 (10.588) | −247.457 | 59,9% | 13,55% |
| sí | sí | −86.568 (10.561) | −185.308 | 57,4% | 13,72% |

El error estándar de P(VAN<0) es de ~0,5 pp en todas las corridas.

**Lectura:**

- **Sin quebrantos, activar mejora el VAN** (+65k determinístico): las
  pérdidas de los años 1-6 se perderían, y activándolas al menos 14/20 se
  deducen.
- **Con quebrantos, activar empeora el VAN** (−50k determinístico, −42k en
  la media del Monte Carlo):
  - El traslado ya aprovecha casi todas las pérdidas pre-productivas en los
    años 8-10.
  - La activación difiere esa deducción a 20 cuotas.
  - 6 de esas cuotas quedan fuera del horizonte (~682k sin deducir).
  - Si el contador confirma que la activación es obligatoria (y no
    optativa), el caso base empeora.

**Decisión: no se regeneran Sobol, el dataset de ML, los surrogates ni la
descomposición de varianza.** Se regeneran **una sola vez, al final**,
después de ERA5-Land (problema abierto de la descarga climática) y de la
inferencia bayesiana, para no correr tres veces lo mismo. Mientras tanto:

- Los parquets de `data/processed/` siguen calculados con el caso fiscal
  anterior (sin quebrantos ni activación).
- El código de `src/sensibilidad.py` y `src/dataset_ml.py` usa los defaults
  de `ParametrosCostos`. Al regenerar van a usar el caso base nuevo (con
  quebrantos) sin tocar nada.
- La pestaña Sobol de la app avisa que los índices no reflejan los
  interruptores fiscales del sidebar.

### Serie climática homogénea: temperatura ERA5-Land, precipitación y ET0 ERA5 (rama `clima-era5`, 2026-11-09)

**El problema.** `climate_fetcher.py` consultaba la API histórica de
Open-Meteo sin `models`, o sea con el default "Best Match". Según la
documentación, Best Match "combines IFS HRES, ERA5 and ERA5-Land
seamlessly", y ECMWF IFS (9 km) está disponible "2017 to present". La misma
página recomienda: "when studying climate change over decades, it is
advisable to exclusively utilise ERA5 or ERA5-Land" y "Select ERA5 or
ERA5-Land for consistent data over multiple decades"
(https://open-meteo.com/en/docs/historical-weather-api).

**El salto de 2017.** Se descargó 1990-2024 con `models=era5_land` y se
comparó con la serie Best Match guardada. En temperatura las dos son
**idénticas año por año entre 1990 y 2016**, y se separan desde 2017, cuando
entra IFS 9 km:

- Tmax media de verano: Best Match queda +1,97 °C por encima en promedio
  desde 2017, y la brecha crece de +1,13 (2017) a +3,06 °C (2024). El test
  de Pettitt sobre la diferencia ubica el cambio en 2017 (p ≈ 0,004).
- Horas de frío: Best Match queda −63 h por debajo en promedio desde 2017
  (entre +31 y −200 h). Mann-Whitney p = 0,004 y Welch p = 0,06; Pettitt no
  lo detecta (p = 0,41) porque la diferencia varía mucho de un año a otro.

| Variable | Fuente | Media | Desvío | MK modif. τ (p) | Sen /año [IC95%] |
|---|---|---|---|---|---|
| Horas de frío | Best Match | 984,3 h | 212,7 | −0,18 (0,074) | −4,83 [−13,05; +1,55] |
| | **ERA5-Land** | **998,7 h** | **220,4** | −0,12 (0,225) | **−2,65 [−11,92; +3,82]** |
| Tmax verano | Best Match | 29,87 °C | 1,98 | +0,59 (<0,0001) | +0,149 [+0,103; +0,191] |
| | **ERA5-Land** | **29,42 °C** | **1,54** | +0,39 (0,001) | **+0,088 [+0,040; +0,131]** |

La tendencia de calor de Best Match estaba inflada por el cambio de modelo.
Con ERA5-Land el calentamiento sigue siendo significativo, pero es de
~3 °C en 1990-2024, no ~5 °C.

**Precipitación y ET0.** Con `models=era5_land` la API devuelve esas dos
columnas vacías. Se descargaron con `models=era5` (1990-2024 completo, sin
faltantes). Comparación con Best Match:

| Variable | Período | Best Match | ERA5 | Diferencia media | Correlación anual |
|---|---|---|---|---|---|
| Precipitación (mm/año) | 1990-2016 | 725,8 | 725,8 | −0,01 (idéntica hora a hora) | 1,000 |
| | 2017-2024 | 188,4 | 419,0 | −230,6 | 0,83 |
| ET0 (mm/año) | 1990-2016 | 1.388,3 | 1.395,9 | −7,6 | 0,995 |
| | 2017-2024 | 1.743,1 | 1.535,7 | +207,4 | 0,77 |

Hasta 2016 Best Match ya usaba ERA5 para la lluvia. La ET0 difiere poco
porque Best Match la calculaba con la temperatura de ERA5-Land. Desde 2017
las dos variables saltan, en sentidos opuestos (menos lluvia y más ET0 en
Best Match), lo que **inflaba la tendencia del déficit hídrico**.

**Fuente por variable** (`FUENTE_POR_VARIABLE` en
`src/data/climate_fetcher.py`; `fetch_climate_data()` arma la serie
homogénea por defecto):

| Variable | Modelo | Archivo |
|---|---|---|
| Temperatura 2 m | ERA5-Land (0,1°) | `data/raw/clima_jocoli_era5_land.parquet` |
| Precipitación | ERA5 (0,25°) | `data/raw/clima_jocoli_era5.parquet` |
| ET0 FAO | ERA5 (0,25°) | `data/raw/clima_jocoli_era5.parquet` |

La serie Best Match queda en `data/raw/clima_jocoli.parquet` solo como
registro (`fetch_climate_data(fuente="best_match")`).

**Motor recalibrado:**

- Frío 998,7 / 220,4 h y calor 29,42 / 1,54 °C (antes 984,3 / 212,7 y
  29,87 / 1,98).
- Rendimiento ideal 3.792,57 kg/ha (antes 3.811,38).
- Correlación frío-calor −0,2767, p = 0,108 (antes −0,2894, p = 0,092),
  sigue no significativa y apagada por defecto.
- La meseta del Monte Carlo sigue en 2.600 kg/ha (2.596,5, EE 2,6).
- Pasan todos los tests.

**Notebook 00 corrido de nuevo** con la serie homogénea (se actualizaron la
fuente de la introducción, la conclusión de la tendencia de calor y las
notas al pie de los gráficos hídricos):

| Indicador | Antes (Best Match) | Ahora (ERA5-Land / ERA5) |
|---|---|---|
| Tmax verano: Sen [IC95%], MK p | +0,149 [0,103; 0,191] °C/año, p < 0,0001 | +0,088 [0,040; 0,131] °C/año, p = 0,001 |
| Tmax verano: aumento 1990-2024 | ~5 °C | ~3 °C |
| Días > 35 °C: media; Sen | 6,2 días; +0,48/año (p < 0,0001) | 3,9 días; +0,17/año (p < 0,0001) |
| Días > 38 °C: media; tendencia | 1,2 días; creciente (p < 0,0001) | 0,3 días; sin tendencia (p = 0,45) |
| Racha > 38 °C: tendencia | creciente (p = 0,002) | sin tendencia (p = 0,42) |
| GDD brotación: media; Sen | 433; +6,2/año | 408; +3,0/año (p = 0,002) |
| Horas de frío: media; Sen; MK p | 984 h; −4,8 h/año; p = 0,074 | 999 h; −2,7 h/año; p = 0,225 |
| Años < 800 h (críticos) | 7 de 35 (20%) | 6 de 35 (17%) |
| Déficit hídrico: media; Sen | 866 mm; +37,7 mm/año | 772 mm; +22,9 mm/año (p = 0,0001) |
| De Martonne: media; Sen | 22,7; −0,89/año | 24,7; −0,62/año (p = 0,0002) |

**Cuidado con la precipitación de ERA5** (problema abierto aparte): da
~656 mm/año de media (726 hasta 2016), cuando en Lavalle llueven
~150-200 mm (el propio notebook dice "no supera los 150 mm"). Eso deja el
De Martonne en ~25 (semihúmedo), incompatible con la síntesis del notebook
("árido a hiperárido"). Ya pasaba con Best Match hasta 2016. Las tendencias
son homogéneas, pero los niveles de lluvia, déficit y De Martonne no son
confiables. El motor no usa precipitación.

### Niveles del capítulo climático corregidos contra normales SMN 1991-2020 (rama `clima-niveles`, 2026-11-09)

**Problema.** La serie homogénea tiene tendencias confiables pero niveles
sesgados en Jocolí: ERA5 da ~656 mm/año de lluvia (682,5 en 1991-2020),
contra 150-250 mm reales, y ERA5-Land subestima la tmax de verano en
~2,5 °C. Con eso el De Martonne daba ~25 (semihúmedo), y la síntesis del
notebook no cerraba.

**Fuente.** Normales climatológicas OMM 1991-2020 del SMN: *WMO
Climatological Standard Normals for 1991-2020*, datos provistos por el
Servicio Meteorológico Nacional, NCEI Accession 0253808
(https://www.nodc.noaa.gov/archive/arc0216/0253808/3.3/data/0-data/Region-3-WMO-Normals-9120/Argentina/,
archivos `MENDOZA_AERO_87418.csv` y `SAN_MARTIN_87416.csv`). La publicación
del SMN, *Estadísticas Climatológicas Normales 1991-2020* (repositorio
institucional, handle 20.500.12160/2506), tiene los mismos datos, pero no
se pudo descargar: el repositorio respondía vacío. Para la cita conviene
bajarla a mano.

| Estación (OMM) | Distancia a Jocolí | Altura | Precip. anual | Tmax ene / feb |
|---|---|---|---|---|
| **Mendoza Aero (87418)**, referencia | ~31 km al S | 704 m | 238,1 mm | 32,8 / 31,0 °C |
| San Martín (87416), control | ~58 km al SE | 653 m | 262,4 mm | 32,9 / 31,2 °C |
| Mendoza Observatorio (87420), descartada (urbana, 827 m) | ~42 km | 827 m | 267,0 mm | 30,7 / 29,2 °C |

**Método** (escalado de medias, `src/data/correccion_sesgo.py`; solo lo usa
el notebook 00, **el motor no se toca**):

- **Precipitación:** factor multiplicativo anual único = 238,1 / 682,5 =
  **0,349**. Conserva el CV y el test de Mann-Kendall (τ idéntico; p
  igual salvo redondeo).
- **Tmax diaria:** corrimiento aditivo mensual = normal − media de la tmax
  diaria de ERA5-Land del mes (1991-2020), de +0,9 °C (junio) a +2,7 °C
  (enero); +2,70 en enero y +2,36 en febrero. Conserva el desvío y la
  pendiente de Sen.
- **ET0:** sin corregir. Las normales no la incluyen (no hay viento para
  Penman-Monteith). Hargreaves con la tmax y la tmin de la normal da
  ~1.451 mm contra 1.413 de ERA5 (~3%).
- **Tmin, horas de frío, heladas, GDD:** sin corregir. La tmin de ERA5-Land
  no tiene sesgo contra la normal (máximo 0,7 °C de diferencia mensual;
  19,1 contra 19,3 °C en enero, 2,7 contra 2,0 °C en julio).
- **Altura:** Jocolí (588 m) está 116 m más bajo que Mendoza Aero; con el
  gradiente estándar sería ~0,75 °C más cálido. Se deja como nota, no se
  aplica.
- **Motor:** no cambia. El factor de calor está centrado en la media de su
  propia serie con el mismo desvío, así que un corrimiento aditivo de la
  tmax no cambia ninguna penalidad. Las horas de frío no se corrigen.

**Antes / después** (1990-2024, notebook 00; MK modificado y Sen; entre
paréntesis, el resultado con San Martín como control):

| Indicador | Sin corregir (ERA5 / ERA5-Land) | Corregido, Mendoza Aero (San Martín) |
|---|---|---|
| Precipitación anual | 656 mm; −15,4 mm/año | **229 mm** (252); −5,4 mm/año (−5,9) |
| Déficit hídrico: nivel | 772 mm | **1.199 mm** (1.176) |
| Déficit hídrico: tendencia | +22,9 mm/año [14,1; 30,9], p = 0,0001 | **+13,0 mm/año** [8,3; 16,9], p < 0,0001 (+13,5) |
| De Martonne: nivel y clase | 24,7, semihúmedo | **8,6, árido** (9,5, árido) |
| De Martonne: tendencia | −0,62/año | −0,22/año (−0,24), p = 0,0002 |
| Tmax media de verano | 29,42 °C | **31,96 °C** (32,10); Sen +0,088 sin cambio |
| Días > 35 °C | 3,9; +0,17/año | **13,0** (13,7); +0,56/año (+0,56) |
| Días > 38 °C | 0,3; sin tendencia (p = 0,45) | **3,0** (3,3); creciente, p < 0,001 |
| Días > 40 °C | 0,06; sin tendencia | **0,66** (0,71); sin tendencia (p = 0,18) |
| Racha máx. > 38 °C | 0,3 días; sin tendencia | **1,6 días** (1,6); creciente, p = 0,001 |
| Racha máx. > 40 °C | 0,06 días; sin tendencia | **0,5 días** (0,5); sin tendencia |
| Horas de frío | 999 h; −2,7 h/año, p = 0,23 | sin cambio (no se corrige) |

Notas:

- La tendencia del déficit baja a la mitad porque la lluvia (que se
  escala) pesa menos y el déficit pasa a estar dominado por la ET0 (sin
  corregir, +7,3 mm/año).
- Los indicadores por umbral (días > 38 °C, rachas) **no** conservan la
  tendencia: con el nivel corregido el umbral cae en otra parte de la
  distribución, y la de días > 38 °C pasa a ser significativa. Es un
  efecto esperado del umbral, no un problema del método.
- Con San Martín los resultados cambian poco: lluvia +23 mm, De Martonne
  +0,9 (sigue árido), tmax +0,15 °C, días > 35 °C +0,7. Las conclusiones
  son las mismas.

La síntesis del notebook 00 se reescribió con los niveles corregidos.
Ahora explicita que las tendencias son de la serie homogénea
ERA5/ERA5-Land, que los niveles están corregidos contra las normales SMN
1991-2020, y que las horas de frío no requieren corrección porque la tmin
no tiene sesgo.

**Base para la penalidad por exceso de calor.** Con la tmax corregida, los
días > 38 °C (3 por verano, crecientes) y las rachas tienen un nivel
realista. Es la base para una futura rama descendente del factor de calor
(hoy una limitación, ver "Limitaciones").

**Rango "óptimo" de 35-38 °C (revisado el 2026-11-09).** El notebook lo
atribuía a Crane y Takeda (1979) y Ferguson (2006), pero Crane y Takeda
(1979) trata la falta de frío invernal, no el calor estival, y no se
encontró una fuente que respalde ese rango. Las referencias consultadas no
coinciden: material de Ferguson (UC Davis) da 25-30 °C y 2.200-2.800
unidades de calor; Zhang et al. (2015) ubican la temperatura crítica alta
del crecimiento del fruto en 32 °C; una circular de extensión de NMSU llama
ideal a más de 38 °C. Se dejó 35-38 °C como **umbral de referencia, a
validar con asesores agronómicos** (notebook 00, celdas de tmax y
síntesis; docstring de `_media_factor_calor`), igual que el daño por
encima de 40 °C. Hay que verificar las referencias completas antes de
citarlas en la tesis.

### Escenario de estrés climático: tendencia de ERA5-Land sin renormalizar (rama `clima-era5`, 2026-11-09)

**Por qué.** En el caso base el clima explica ~5% de la varianza del VAN
(descomposición por fuente). **Ese 5% es en parte por construcción:** el
rendimiento ideal se normaliza (`RENDIMIENTO_IDEAL_KG_HA = 3.000 /
E[factores]`) para que, en el clima medio histórico, el rendimiento esperado
sea el del Excel. El clima, entonces, solo agrega dispersión alrededor de
una media que no puede mover. Si el clima cambia de nivel (tendencia), esa
normalización lo esconde. El director pidió no armar un submodelo
climático, sino evaluar ese efecto con un **escenario de estrés**.

**Qué hace** (`ParametrosMC(estres_climatico=True,
estres_variante="puntual" | "extremo")`, `medias_climaticas()` en
`src/monte_carlo.py`):

- Las medias de horas de frío y tmax de verano se desplazan cada año del
  proyecto según la pendiente de Sen de ERA5-Land 1990-2024, extrapolada
  desde 2024: media(t) = media histórica + pendiente × (2026 + t − 2024).
  El año 0 del proyecto se toma como 2026 (el de los USD constantes; el
  Excel no fija un año de inicio), así que el año 1 es 2027 y el año 20 es
  2046. El desvío no cambia.
- **No se renormaliza** el rendimiento ideal: queda la constante del caso
  base (3.792,57 kg/ha), para que la tendencia sí baje (o suba) el
  rendimiento medio.
- Con "clima" en `fuentes_fijas`, el factor fijo es el esperado en la media
  de cada año.

| Variante | Frío (h/año) | Calor (°C/año) | Frío año 1 → 20 | Calor año 1 → 20 |
|---|---|---|---|---|
| Puntual (Sen) | −2,65 | +0,088 | 990,8 → 940,4 h | 29,68 → 31,36 °C |
| Extremo del IC95% | −11,92 | +0,131 | 962,9 → 736,5 h | 29,81 → 32,30 °C |
| Solo frío (extremo) | −11,92 | 0 | 962,9 → 736,5 h | 29,42 (constante) |

La tendencia de frío **no es significativa** (MK modificado p = 0,225, IC95%
[−11,92; +3,82]): se usa solo como estrés. La de calor sí (p = 0,001).

**Interpretación: el riesgo climático dominante es el frío.** En el
modelo, el factor de calor solo penaliza la **falta de acumulación
térmica** (veranos más frescos que la media histórica); un verano igual o
más cálido vale 1. Por eso calentar no resta: lleva el factor a 1 y sube
levemente el rendimiento, y el extremo +0,131 °C/año del IC95% es, en el
motor, el borde *favorable*. El riesgo climático dominante es la **pérdida
de horas de frío**, consistente con el alto requerimiento de frío de la
variedad Kerman (del orden de 1.000 h bajo 7 °C). La penalidad por exceso
de calor (> 38-40 °C en la apertura de cáscara) **no se modela**: queda
como limitación (ver "Limitaciones"). Por eso se agregó la variante "Solo
frío (extremo)", que aplica solo la tendencia de frío del extremo del
IC95% y deja el calor sin tendencia. Por separado (10.000 simulaciones,
caso base):

| Solo esa tendencia | Meseta (kg/ha) | VAN medio | P(VAN<0) |
|---|---|---|---|
| Frío puntual | 2.517 | −163.694 | 59,9% |
| Calor puntual | 2.650 | +41.311 | 52,3% |
| Frío extremo | 2.202 | −623.358 | 76,0% |
| Calor extremo | 2.659 | +61.309 | 51,6% |


**Resultados** (caso base con quebrantos, escenario de precio base, AR(1)
en niveles, 10.000 simulaciones, semilla 42). Meseta = rendimiento medio de
los años 12-20; fracción de varianza del clima de
`scripts/descomponer_varianza.py base 10000 niveles [puntual|extremo]`
(simulaciones antitéticas, IC95% bootstrap):

| | Sin estrés | Puntual | Extremo IC95% | Solo frío (extremo) |
|---|---|---|---|---|
| Meseta (kg/ha), EE ≈ 2,6 | 2.596,5 | 2.567,6 | 2.254,3 | 2.201,5 |
| Meseta año 12 → año 20 | 2.590 → 2.590 | 2.574 → 2.547 | 2.334 → 2.159 | |
| VAN medio (EE ≈ 10.600) | −47.614 | −75.948 | −534.225 | −623.358 |
| P(VAN<0) (EE ≈ 0,5 pp) | 55,3% | 56,9% | 73,6% | **76,0%** |
| Clima: fracción al quitar (IC95%) | 4,6% (3,5–5,8) | 5,1% (3,8–6,3) | 7,9% (6,4–9,4) | 8,4% (6,9–10,0) |
| Clima: fracción sola | 5,1% | 5,6% | 8,0% | 8,3% |

Sin estrés, el VAN medio da −47.614 contra −44.421 antes de la
recalibración climática: la diferencia (~3.200) está dentro del error de
muestreo y es efecto de la calibración ERA5-Land (rendimiento ideal más
bajo, distinto consumo de `rng` por el muestreo por rechazo de la Beta).

Lectura:

- **La tendencia puntual casi no mueve el resultado** (−1,1% en la meseta,
  −28k en el VAN, +1,6 pp en P(VAN<0)): el frío baja poco y el calor
  compensa en parte.
- **El extremo sí es un riesgo serio:** la meseta cae 13% (−17% al año 20),
  el VAN medio cae ~487k y P(VAN<0) sube a 74%. Pero se apoya en una
  tendencia de frío **no significativa**: es un escenario de estrés, no
  una proyección.
- **La fracción de varianza del clima casi no cambia** (5% → 8%): el estrés
  mueve sobre todo la **media**, no la dispersión. Por eso la
  descomposición de varianza, por sí sola, subestima el riesgo climático, y
  el efecto del clima se evalúa con este escenario y no con el 5%.

Detalle técnico: en `run_monte_carlo` el estrés cambia las realizaciones de
precio (`rng.beta` muestrea por rechazo y consume una cantidad de números
que depende de las medias), así que la comparación sin estrés / con estrés
no está pareada simulación a simulación. En la versión antitética sí lo
está (todo por PPF), y la descomposición de varianza usa esa.

App: radio "Estrés climático" en el sidebar (sin estrés / puntual /
extremo / solo frío extremo). Sobol y el dataset de ML no se regeneran: se hace una sola vez al
final, después de ERA5-Land y del bayesiano.

### Interpretación del rendimiento de plena producción (verificado contra el código, 2026-11-05; recalibrado con ERA5-Land el 2026-11-09)

Los 3.000 kg/ha del Excel (Supuestos!B20) son, en el motor, el rendimiento
**esperado** de plena producción en el clima de Jocolí, no un techo. El
motor lo logra con una constante de escala mayor, que se reduce al
multiplicarla por factores que solo penalizan.

**(a) Funciones de frío y calor.** `_media_factor_frio()` y
`_media_factor_calor()` (`src/monte_carlo.py`, líneas 117 y 156) valen 1,00
cuando la variable climática está en su media histórica o por encima, y
penalizan linealmente por debajo:

| Factor | Variable | Centro (factor 1) | Zona moderada (0,70-1,00) | Severa (0,40-0,70) |
|---|---|---|---|---|
| Frío | horas < 7 °C, mayo-sep | ≥ 998,7 h | 798,7-998,7 h | < 798,7 h |
| Calor | tmax diaria media, ene-feb | ≥ 29,42 °C | 22,12-29,42 °C | < 22,12 °C |

Nunca superan 1: un año mejor que la media no suma, solo no resta. El
centro es la media del sitio, no un óptimo agronómico (1.000 h; 35-38 °C, este último sin fuente, a validar con asesores),
para no penalizar dos veces el clima típico de Jocolí, que ya está implícito
en los 3.000 kg/ha.

La calibración está escrita a mano en `src/monte_carlo.py` (líneas 45-48:
998,7 / 220,4 h y 29,42 / 1,54 °C) y coincide con
`data/processed/features_climaticas.parquet` (35 años, 1990-2024: medias
998,74 h y 29,42 °C, desvíos muestrales 220,44 h y 1,54 °C). Ese parquet sale
de la temperatura de `data/raw/clima_jocoli_era5_land.parquet`, descargada
por `src/data/climate_fetcher.py` de la API histórica de Open-Meteo
(`archive-api.open-meteo.com`, `models=era5_land`) para −32,5833 /
−68,6833. Hasta el 2026-11-09 la calibración era 984,3 / 212,7 h y
29,87 / 1,98 °C, sobre la serie "Best Match" (ver "Serie climática
homogénea").

Tres precisiones para el texto:

- **"Años normales o buenos"** quiere decir aquí "en la media histórica o por
  encima". Con las variables normales del motor, la mitad de los años se
  penaliza por construcción. En la serie real son el 51% de los años en frío
  y el 46% en calor.
- **"Valor 1" es la media del factor, no cada valor sorteado.** El factor
  sorteado es una Beta con esa media (precisión κ = 15). En un año sin
  penalidad la media se recorta a 0,9999 para que la Beta exista, así que el
  factor sorteado es ≈ 1 pero siempre ≤ 1.
- **ERA5-Land fijado explícitamente** desde el 2026-11-09
  (`models=era5_land`). Antes la consulta no pasaba `models` y usaba
  "Best Match", que desde 2017 es ECMWF IFS (ver "Serie climática
  homogénea").

**(b) Medias de los factores.** `_esperanza_factor_frio()` y
`_esperanza_factor_calor()` integran numéricamente cada función contra una
Normal(media, desvío) con la calibración de arriba:

| Factor | Media en el motor (Normal) | Media empírica sobre los 35 años |
|---|---|---|
| Frío | **0,892660** (0,893) | 0,8968 |
| Calor | **0,974752** (0,975) | 0,9740 |
| Supervivencia de plantas, 1 − Beta(2, 20) | 0,909091 (= 20/22) | — |
| **Producto** | **0,791020** | |

Las medias 0,893 y 0,975 que se citan en el texto son las del motor (con la
Normal), no las empíricas. Con Best Match eran 0,895 y 0,968 (producto
0,787117). La vecería no entra en el producto: tiene
media 1 por construcción (`_media_veceria()`).

**(c) Parámetro de escala.**

    RENDIMIENTO_IDEAL_KG_HA = RENDIMIENTO_VALIDADO_KG_HA / _producto_esperado_factores()
                            = 3.000 / 0,791020 = 3.792,5695 kg/ha

(con Best Match era 3.000 / 0,787117 = 3.811,38). Se define en
`src/monte_carlo.py`, línea 349. `RENDIMIENTO_VALIDADO_KG_HA`
(línea 37) se lee de Supuestos!B20 a través de `data/modelo_v2/supuestos.csv`
(`rendimiento_plena_kg_ha`). El 3.792,57 es el default de
`ParametrosMC.rendimiento_plena` (línea 363), y no está escrito en ningún
lado: se recalcula al importar el módulo. Si cambian la calibración
climática, la de supervivencia o el Excel, cambia solo. Es una constante de
normalización, no un rendimiento observable: haría falta que frío, calor y
supervivencia valieran 1 a la vez, y la supervivencia siempre es < 1.

En la meseta (años 12-20) la curva de Monte Carlo vale 0,8667, el promedio
de la curva del Excel en esos años. Por eso el rendimiento esperado de un
año de meseta es 3.792,57 × 0,8667 × 0,791020 = 2.600 kg/ha, igual que el
Excel (0,8667 × 3.000); el Monte Carlo de 10.000 simulaciones da 2.596,5
(EE 2,6). El rendimiento sin penalidades climáticas es
3.792,57 × 0,8667 = 3.287 kg/ha. Por eso un año de buen clima con año alto
de vecería supera los 3.000 (ver el problema abierto sobre la amplitud de
la vecería).

## Problemas abiertos

### ~~La descarga climática no fija ERA5-Land (`models` sin especificar)~~ — resuelto el 2026-11-09 (rama `clima-era5`, ver "Serie climática homogénea")

`src/data/climate_fetcher.py` consulta la API histórica de Open-Meteo sin
el parámetro `models`, así que usa el default "Best Match". Los comentarios
del motor y el texto de la tesis dicen "ERA5-Land". Según la documentación
de Open-Meteo, Best Match combina IFS HRES, ERA5 y ERA5-Land. Mezclar
fuentes puede introducir una discontinuidad en la serie (un salto de nivel
o de varianza donde cambia el modelo), y eso importa para estimar
tendencias (Mann-Kendall / Sen en el Módulo 0), además de para la media y
el desvío que calibran el motor.

**Decisión (2026-11-05):** se resuelve en la rama de la restricción
climática, todo junto:

1. Fijar `models=era5_land` en `climate_fetcher.py`.
2. Volver a descargar 1990-2024.
3. Recalibrar las constantes de frío y calor de `src/monte_carlo.py`
   (hoy 984,3 / 212,7 h y 29,87 / 1,98 °C). Con ellas cambian solos
   `RENDIMIENTO_IDEAL_KG_HA` y las medias de los factores.
4. ~~Regenerar Sobol, el dataset de ML, los surrogates y la descomposición de
   varianza.~~ Cambiado el 2026-11-09: no se regeneran en esa rama, sino
   una sola vez al final, después de ERA5-Land y de la inferencia
   bayesiana (ver "Caso base fiscal").

**Antes de cambiar nada**, al arrancar esa rama: comparar las dos series
(default Best Match vs. `era5_land`) en horas de frío y temperatura de
verano. Para cada una: media, desvío y tendencia (Mann-Kendall modificado
y pendiente de Sen, como en el Módulo 0). Presentarle la comparación a la
usuaria y recién después tocar constantes o datos. Hasta entonces no se
toca nada.

### ~~Precipitación de ERA5 sesgada al alza en Jocolí (~656 mm/año contra ~150-200 reales)~~ — resuelto el 2026-11-09 para el capítulo climático (rama `clima-niveles`, ver "Niveles del capítulo climático corregidos contra normales SMN 1991-2020"; se usó la opción 2 con normales en vez de una serie de estación)

La precipitación de ERA5 (0,25°) en el punto de Jocolí da 655,7 mm/año de
media en 1990-2024 (725,8 hasta 2016), unas 3-4 veces la lluvia real de
Lavalle. Es un sesgo conocido de los reanálisis gruesos al pie de los Andes.
Con esos niveles, el De Martonne medio da ~25 (semihúmedo) y el déficit
hídrico ~772 mm, contra la síntesis del notebook 00, que habla de un sitio
"árido a hiperárido" con lluvia que "no supera los 150 mm".

No afecta al motor (solo usa temperatura), pero sí al Capítulo 2. Opciones:

1. Reportar solo tendencias de precipitación, déficit y De Martonne (la
   serie es homogénea), no niveles.
2. Corregir el sesgo con una estación local (p. ej. INTA, SMN Mendoza Aero)
   por escalamiento mensual.
3. Usar un producto de precipitación más adecuado para zonas áridas
   (CHIRPS, MSWEP).

A decidir con el director. La síntesis del notebook 00 (celda "Síntesis e
interpretación agronómica") también afirma que la tmax de verano está "en el
rango óptimo 35-38 °C" la mayor parte del período, y la media es 29,4 °C:
revisar ese párrafo.

### Valores de referencia de las combinaciones fiscales fijados en el test

El Excel se guarda en el caso base (B64 = 1, B66 = 0). Su caché solo tiene
esos valores: el importador los exporta y el test verifica que los CSV sigan
sincronizados con el .xlsx.

Las otras tres combinaciones de quebrantos y activación están escritas a
mano en `REFERENCIAS` (`tests/test_consistencia_excel.py`):

- VAN y TIR de cada combinación.
- Quebrantos utilizados por año.
- Total activado (2.272.848,83) y cuota de amortización (113.642,44).

El caso base también está fijado ahí, y un test verifica que coincida con el
CSV. Los valores se verificaron recalculando el Excel en cada combinación
con la librería `formulas`, y coinciden al centavo. Pero **no se actualizan
solos**: si cambia cualquier supuesto del Excel que mueva el EBIT o el OPEX
pre-productivo, hay que volver a tomarlos. Para eso:

1. Abrir el Excel y poner B64 y B66 en cada combinación.
2. Leer Flujo!B5, Flujo!B6, Flujo!32 y Flujo!33-34.
3. Volver a dejar el caso base (B64 = 1, B66 = 0) antes de guardar.

### Consulta al contador: ¿activar el OPEX pre-productivo como costo de implantación?

**Modelado como sensibilidad desde el 2026-11-09:** Supuestos!B66,
`ParametrosCostos(activar_opex_pre=...)` y una casilla en la app. Ver
"Caso base fiscal".

En el caso base, el OPEX de los años pre-productivos (1-6) se deduce como
gasto del año. Con el traslado de quebrantos a 5 años, parte de esas
pérdidas vence antes de que haya ganancias (años 1-2 y parte del 3).

Activar ese OPEX y amortizarlo en 20 años **empeora** el VAN cuando hay
quebrantos: −117.716 contra −67.346. Lo mejora solo si no hay quebrantos.
Hay que preguntarle al contador:

1. ¿La activación es optativa u obligatoria en Ganancias (RT 22 / NIC 16
   son normas contables, no fiscales)?
2. ¿La vida útil de 20 años es la correcta para el monte frutal?
3. ¿Se confirma el traslado de quebrantos a 5 años en valores actualizados?

Si la activación resulta obligatoria, pasa a ser el caso base y hay que
cambiar el default.

### Amplitud de la vecería y P90 de producción por encima de 3.000 kg/ha — pendiente de calibrar con los asesores

Detectado al revisar la app (2026-11-04): el P90 de producción en la meseta
llega a ~3.600 kg/ha (años 12-20, 10.000 simulaciones: media 2.597, P50
2.453, P90 3.638, P99 3.846, máximo 3.914; el 35% de los años-simulación
supera 3.000), por encima de los 3.000 kg/ha de plena producción del Excel.
**La media no cambia**: coincide con la del Excel (0,867 × 3.000 = 2.600).

De dónde sale:

1. **Clima**: los factores de frío y calor solo penalizan (valen 1 en un
   año típico o mejor), con media 0,895 y 0,968. Para que la media cierre,
   la curva se normaliza a 3.811 kg/ha al 100% (`RENDIMIENTO_IDEAL_KG_HA`),
   así que un año de buen clima da ~3.300 × 0,91 de supervivencia ≈ 3.000.
   Sin vecería, el 26% de los años ya supera 3.000.
2. **Vecería**: normalizada a media 1, el año alto vale ×1,19 y el bajo
   ×0,77. La relación **año alto / año bajo es ≈ 1,6× en el modelo**
   (factor bajo Uniforme(0,60; 0,70) respecto del alto), contra **≈ 1,33×
   implícito en el Excel** (su meseta va de 0,75 a 1,0).

Pendiente de definir con los asesores agronómicos (Facundo y Patricio):

- Si los 3.000 kg/ha del Excel son el **promedio** de una finca madura o
  un **techo** (año alto con buen clima). Si son promedio, superarlos en un
  año alto es esperable; si son techo, el modelo los excede hasta ~30%.
- La relación año alto / año bajo en fincas maduras de la zona, para
  calibrar `veceria_factor_min/max` (y, si hace falta, la precisión del
  ruido climático).

Con eso, recalibrar la AMPLITUD (vecería y clima) manteniendo la media en
2.600, en lugar de truncar en 3.000: el truncamiento baja la media (habría
que reescalar) y acumula probabilidad justo en el tope. No se cambió nada
todavía; cualquier recalibración mueve el desvío del VAN y P(VAN<0) y obliga
a regenerar Sobol, dataset y surrogates.

### Pendiente para la corrida final: Sobol con n_base = 256

Con n_base = 128 (Sobol de 8 variables, precio en niveles, 2026-11-04), en
el escenario pesimista los IC bootstrap de tasa_descuento y
precio_nivel_mult se superponen: ST 0,42 (±0,13) contra 0,37 (±0,15) sobre
el VAN medio y 0,72 (±0,31) contra 0,52 (±0,25) sobre P(VAN<0). No se puede
afirmar cuál de los dos pesa más en ese escenario. En la corrida final,
regenerar los dos parquets con `n_base=256` (2.560 evaluaciones por
escenario y métrica, ~45 minutos con las dos métricas en paralelo); el
ancho de los IC debería bajar en un factor de ~√2. En P(VAN<0) del
pesimista parte del ruido viene de que muchos puntos dan probabilidad
cerca de 1; si con 256 los IC siguen superpuestos, reportar que la
diferencia no se resuelve en vez de subir más n_base.

### ⚠️ EL CAPEX ESTÁ INCOMPLETO — faltan Red antigranizo y Paneles solares — el VAN/P(VAN<0) actuales NO son el número final

**Superado por la Fase C (2026-11-04):** el CAPEX del Excel v2 ya incluye
el sistema solar de bombeo (USD 384.625) y deja la red antigranizo en 0 por
decisión explícita ("no incluida en Fase I"). Se conserva la entrada como
historia.

Vigente desde 2026-09-24 (Fase B, resincronización del CAPEX a 120 ha —
ver "Resuelto" más arriba para el detalle completo). Dos ítems de
`data/external/capex.csv` siguen **sin cotizar a propósito** (`costeado=NO`,
`total_usd=0`), porque todavía no están confirmados:

- **Red antigranizo**: se mencionó informalmente un monto de USD 16.400,
  pero sin confirmar con proveedor. No incluido.
- **Paneles solares**: la familia lo está cotizando activamente. No
  incluido.

Mientras estos dos ítems sigan en 0, `CAPEX_INICIAL_USD_HA`
(USD 10.409,02/ha) está **subestimado** y **VA A SUBIR** cuando se
confirmen. Cualquier VAN medio, `P(VAN<0)` o TIR que salga del motor HOY
(incluida la comparación antes/después de la entrada "Resuelto" de esta
misma fase: VAN medio USD 10.121.354, `P(VAN<0)`=1,14% a 120 ha) es
**PROVISORIO** — no citarlo como el resultado final del proyecto ante Eze
ni en la tesis hasta que estos dos ítems tengan cotización real y el motor
se vuelva a correr con el CAPEX completo.

### Barridos de ML/Sobol y defaults de superficie sin alinear con el CAPEX de Fase B (120 ha)

Anotado el 2026-09-28, en la revisión manual del commit de Fase B. No
rompe nada hoy (`dataset_ml.py` y `sensibilidad.py` corren sin error con el
CAPEX nuevo, verificado con N chico), pero hay que resolverlo **antes** de
regenerar dataset/Sobol/modelos:

- **El rango de `capex_extra_pct` ([0%, 30%]) está calibrado para el CAPEX
  viejo** (`ESPACIO_PARAMETROS` en `src/dataset_ml.py`, `PROBLEMA_SOBOL` en
  `src/sensibilidad.py`). Se pensó como recargo por los ítems sin cotizar
  de entonces (riego, pozo, represa, paneles) sobre USD 45.160,52/ha. Ahora
  se aplica sobre USD 10.409,02/ha y lo sin cotizar es otro conjunto (red
  antigranizo, paneles, tuberías/filtros, represa, subsolado, tecnología).
  Como orden de magnitud, la triangular vieja de riego sola equivalía a
  ~2.800-3.500 USD/ha, es decir ~27-34% de la base nueva: el techo de 30%
  podría quedar corto. Revisarlo cuando se confirmen antigranizo y paneles.
- **Los rangos de hectáreas no cubren las 120 ha del plan**: `hectareas`
  en `(25, 100)` en `dataset_ml.py` y `[50, 100]` en Sobol. Cualquier uso
  del surrogate o de los índices de Sobol a 120 ha es extrapolación (ver
  también la entrada del slider de 300 ha más abajo).
- **Los defaults de hectáreas siguen en 50**, sin alinear con la base de
  120 ha: `ParametrosCostos.hectareas`, `HECTAREAS` en
  `src/monte_carlo.py` (default de `ParametrosMC.hectareas`) y el `value`
  del slider en `app.py`. Además de lo obvio (el default no es el
  proyecto), agrava el problema de los costos de una sola vez escalados
  linealmente (ver "Quedó pendiente" en la entrada de Fase B).

### `st.markdown` rompe el formato de P10/P50/P90 cuando P10 es negativo (app.py)

Detectado el 2026-09-23 probando la UI en el navegador tras el cambio de
`modo_precio` (más común de ver ahora que con AR(1) el P10 da negativo más
seguido, pero el bug es preexistente, no introducido por ese cambio). La
línea `st.markdown(f"**P10:** US$ {p10:,.0f}  ·  **P50:** US$ {p50:,.0f}  ·
**P90:** US$ {p90:,.0f}")` en la pestaña "Distribución del VAN": cuando
`p10` es negativo, el texto resultante contiene dos `$` (de "US$") con un
número negativo en el medio, y Streamlit interpreta ese tramo como
delimitador de LaTeX en vez de texto literal — rompe el formato en pantalla
(muestra fórmula en vez de "US$ -667.568"). Arreglo simple: no usar el
símbolo `$` literal (reemplazar "US$" por "USD" en ese f-string, o escapar
con `\$`). No se corrigió en este cambio por estar fuera de su alcance.

### Los parámetros clave no tienen soporte bibliográfico

Algunos números que están en el código son supuestos que hay que citar o justificar:
- Los factores de la función de transferencia de frío (0.40, 0.70, 1.00) — buscar en Ferguson (2006) o Ruiz et al. (2018)
- Los parámetros de la cadena de Markov de vecería (p_bajo_si_alto = 0.65, p_alto_si_bajo = 0.80) — buscar en Polito & Pinney (1999) o datos INTA
- La temperatura base GDD = 10 °C — Crane & Takeda (1979)
- El umbral de 800 hs como crítico y 1.000 hs como óptimo — Goldhammer (1995)
- La inversión inicial de USD 18.000/ha — necesita cotización real o fuente de INTA / plan de negocios

### Inferencia bayesiana pendiente

Ver Paso 4 más abajo — reemplazar los supuestos ad hoc de frío/vecería por estimaciones con MCMC (PyMC).

### Deuda técnica menor en `src/costos.py`/`src/monte_carlo.py`

También detectado por `/code-review ultra` el 2026-08-26, sin corregir (no
son bugs, son limpieza pendiente):

- `costo_operativo_anual()` se recalcula dos veces por corrida: una vez
  dentro de `flujo_caja_neto()` y otra vez en `_orquestar_resultado()` solo
  para poblar la columna `opex_usd`. Trabajo duplicado, no afecta el
  resultado.
- El `if not estocastico: return ...` (capex/opex en cero/uno) está
  copy-pasteado idéntico en las cuatro funciones `simulate_capex_extra`,
  `simulate_capex_extra_antitetico`, `simulate_opex_multiplicador` y
  `simulate_opex_multiplicador_antitetico` en vez de resolverse una sola
  vez -- cualquier cambio futuro a ese caso especial requiere tocar las
  cuatro en simultáneo.

### La interfaz Streamlit permite simular hasta 300 ha, fuera del rango barrido para ML/Sobol

Anotado el 2026-08-30 (Fase 4, 2ª iteración). El slider de `hectareas` de
`app.py` llega a 300 ha. El **motor** lo soporta sin problema: se verificó
que `run_monte_carlo()` con `hectareas=300` corre sin error y que el VAN
medio escala exactamente 6x respecto de 50 ha (CAPEX, OPEX e ingresos son
lineales en superficie; `P(VAN<0)` y TIR quedan invariantes, como se
espera). La simulación de la interfaz llama directo al motor, no al
surrogate, así que esto es correcto.

Lo que **no** cubre 300 ha:
- `ESPACIO_PARAMETROS` en `src/dataset_ml.py`: `hectareas` en `(25.0, 100.0)`
  — el dataset sintético de train/test y por lo tanto el modelo ML surrogate
  sólo vieron hasta 100 ha.
- `PROBLEMA_SOBOL` en `src/sensibilidad.py`: `hectareas` en `[50.0, 100.0]`
  — los índices de `data/processed/sobol_indices.parquet` se calcularon en
  ese rango.

Si en algún momento se usa el modelo ML o se interpretan los índices de
Sobol para escenarios de >100 ha, es **extrapolación fuera del rango de
entrenamiento** y hay que decirlo explícito (o re-barrer con el piso/techo
ampliado). No es urgente: hoy la interfaz sólo usa el motor.

### `modo_precio="ar1"` propagado a app.py y sensibilidad.py; Sobol/dataset/modelos regenerados

Resuelto el 2026-09-23 (Fase A, paso 2 — cierra el punto 3 del feedback de
Eze: que la elección del generador de precio no quedara implícita/heredada
en ningún caller). Sobre la consolidación de `ParametrosMC.modo_precio` (ver
la entrada "Resuelto" anterior), quedaban dos lugares que heredaban el
triangular viejo en silencio: `app.py` (vía `run_monte_carlo()`) y
`src/sensibilidad.py` (vía `run_monte_carlo_antitetico()` en
`_evaluar_metrica()`). Ninguno de los dos tenía en su docstring una
justificación puntual para preservar el triangular a propósito — era
inercia del código anterior a que existiera el flag, así que se corrigieron
ambos.

**Cambios:**

- `app.py`: nuevo selector "Modelo de precio" en el sidebar (`st.selectbox`,
  opciones AR(1)/triangular, default AR(1)). Se corrigió el texto de ayuda
  de "Escenario de precio" (ya no afirma "distribución triangular" como si
  fuera el único modelo) y se agregaron menciones al modo de precio activo
  en la pestaña "Comparar escenarios" y un aviso en la pestaña "Sensibilidad
  (Sobol)" cuando el modo seleccionado no coincide con el usado para
  pre-calcular esos índices (siempre AR(1) ahora).
- `src/sensibilidad.py`: `_evaluar_metrica()` fija `modo_precio="ar1"`
  explícito al construir `ParametrosMC` -- mismo patrón que ya usa para
  `capex_opex_estocastico=False`/`correlacionar_frio_calor=False`. Se
  eligió `"ar1"` (no `"triangular"`) porque Sobol debe analizar el
  simulador "oficial" (el que corre `app.py` por default), no el modelo
  naive.
- `src/dataset_ml.py` **sin cambios** (ya usaba AR(1) vía
  `run_monte_carlo_precio_historico()`).

**Dataset LHS (`src/dataset_ml.py`) regenerado para confirmar**: 685s total
(train 521s + test 164s). **Byte-idéntico** al commiteado
(`DataFrame.equals` = True, 2400×19 train y 600×19 test) — no cambió, como
se esperaba, porque ya corría en AR(1) antes de este cambio.

**Sobol regenerado** (`n_base=128`, mismos parámetros que la corrida
anterior; 2055s total): acá SÍ cambian los números, porque antes corría con
el triangular heredado y ahora con AR(1) explícito.

VAN medio (ST, promedio entre escenarios):

| parámetro | ST viejo (triangular) | ST nuevo (AR1) |
|---|---:|---:|
| tasa_descuento | 0,8934 | 0,8856 |
| hectareas | 0,0763 | 0,0930 |
| capex_extra_pct | 0,0378 | 0,0248 |
| p_bajo_si_alto | 0,00518 | 0,00459 |
| precision_factor_frio | ~0 | ~0 |
| precision_factor_calor | ~0 | ~0 |

Riesgo (`prob_van_negativo`, ST):

| parámetro | ST viejo (triangular) | ST nuevo (AR1) |
|---|---:|---:|
| tasa_descuento | 0,9340 | 0,9345 |
| capex_extra_pct | 0,1584 | 0,0663 |
| p_bajo_si_alto | 0,0195 | 0,0075 |
| precision_factor_frio | 0,0003 | 0,0001 |
| precision_factor_calor | 0,0001 | 0,0001 |
| hectareas | 0,0000 | 0,0000 |

**`tasa_descuento` sigue dominando lejos, en ambos targets y en las dos
corridas** — el ranking no cambió de orden. Lo que sí se mueve: con AR(1),
`hectareas` gana algo de peso en el VAN medio (0,076→0,093, la escala
importa un poco más cuando el precio ya no se "cancela" entre años vía el
triangular independiente) y `capex_extra_pct` pierde peso en ambos targets,
más marcado en riesgo (0,158→0,066) — con AR(1) el precio explica una
porción mayor de la varianza de `prob_van_negativo` que antes se le
atribuía en parte al ruido de CAPEX/OPEX vía correlación espuria con la
semilla compartida, así que `capex_extra_pct` queda con menos varianza
residual para explicar. `precision_factor_frio`/`_calor` siguen en ~0 en
ambas corridas (correcto: no mueven la media por construcción).

**Desagregado por escenario de precio** (las tablas de arriba son el
promedio entre los tres; esta es la comparación completa, `S1`/`ST`, viejo
triangular vs. nuevo AR(1) -- `precision_factor_frio`/`_calor` ~0 en los
seis casos, omitidas):

*`van_neto_medio_usd`:*

| Escenario | Parámetro | S1 viejo (tri) | ST viejo (tri) | S1 nuevo (AR1) | ST nuevo (AR1) |
|---|---|---:|---:|---:|---:|
| pesimista | tasa_descuento | 0,8710 | 0,8986 | 0,9003 | 0,9342 |
| pesimista | capex_extra_pct | 0,0662 | 0,0692 | 0,0471 | 0,0461 |
| pesimista | hectareas | 0,0215 | 0,0505 | 0,0090 | 0,0317 |
| pesimista | p_bajo_si_alto | 0,0075 | 0,0063 | 0,0064 | 0,0057 |
| base | tasa_descuento | 0,8845 | 0,9223 | 0,8560 | 0,8958 |
| base | hectareas | 0,0361 | 0,0528 | 0,0741 | 0,0863 |
| base | capex_extra_pct | 0,0338 | 0,0307 | 0,0235 | 0,0197 |
| base | p_bajo_si_alto | 0,0054 | 0,0051 | 0,0045 | 0,0045 |
| optimista | tasa_descuento | 0,8187 | 0,8592 | 0,7858 | 0,8267 |
| optimista | hectareas | 0,1168 | 0,1256 | 0,1548 | 0,1608 |
| optimista | capex_extra_pct | 0,0174 | 0,0135 | 0,0121 | 0,0085 |
| optimista | p_bajo_si_alto | 0,0040 | 0,0041 | 0,0033 | 0,0036 |

*`prob_van_negativo`:*

| Escenario | Parámetro | S1 viejo (tri) | ST viejo (tri) | S1 nuevo (AR1) | ST nuevo (AR1) |
|---|---|---:|---:|---:|---:|
| pesimista | tasa_descuento | 0,9393 | 0,9588 | 0,9523 | 0,9418 |
| pesimista | capex_extra_pct | 0,0205 | 0,0605 | 0,0524 | 0,0503 |
| pesimista | p_bajo_si_alto | 0,0049 | 0,0079 | 0,0079 | 0,0059 |
| base | tasa_descuento | 0,9072 | 0,9378 | 0,9329 | 0,9386 |
| base | capex_extra_pct | 0,0412 | 0,1016 | 0,0563 | 0,0555 |
| base | p_bajo_si_alto | -0,0003 | 0,0102 | 0,0099 | 0,0059 |
| optimista | tasa_descuento | 0,5590 | 0,9054 | 0,8789 | 0,9232 |
| optimista | capex_extra_pct | 0,1973 | 0,3132 | 0,0696 | 0,0929 |
| optimista | p_bajo_si_alto | -0,0323 | 0,0405 | 0,0051 | 0,0107 |

(`hectareas` ST=0,0000 en los tres escenarios de `prob_van_negativo`, en
ambas corridas — omitida de la tabla por no aportar información.)

`tasa_descuento` es el ST más alto en los 6 casos (2 targets × 3
escenarios), sin excepción, en ambas corridas. El orden relativo de las
demás variables tampoco cambió en ningún caso -- lo que se mueve son las
magnitudes, y ahí hay dos observaciones puntuales que no se ven en el
promedio:

- **`capex_extra_pct` pierde peso fuerte en riesgo, sobre todo en
  optimista**: ST 0,313→0,093 (cae a menos de un tercio). En `base`
  también cae bastante (0,102→0,056).
- **En `prob_van_negativo`/optimista con el triangular viejo había un gap
  S1-ST enorme para `tasa_descuento`** (S1=0,559 vs. ST=0,905 — 0,35 de
  diferencia, señal de mucha interacción no explicada por el efecto de
  primer orden). Con AR(1) ese gap casi se cierra (S1=0,879 vs. ST=0,923 —
  0,04 de diferencia). Interpretación: con el triangular, buena parte de
  esa "interacción" no eran los 6 parámetros de Sobol interactuando entre
  sí, sino ruido de precio i.i.d. por año que se colaba como varianza de
  interacción espuria en las evaluaciones repetidas con semilla fija; el
  AR(1) -- al tener su propia estructura de persistencia en vez de ruido
  i.i.d. -- redistribuye esa varianza de forma distinta, dejando un
  resultado más cercano a un modelo aditivo en ese escenario.

**Modelos ML reentrenados** (`src/entrenar_modelo.py`, mismo dataset →
mismos R² que antes, sin sorpresas): RF 0,9861 / LightGBM 0,9926
(`van_neto_medio_usd`); RF 0,9913 / LightGBM 0,9953 (`prob_van_negativo`).
La tabla de importancia de features del RF sigue liderada por
`tasa_descuento`/`hectareas`/`escenario`, consistente con el ranking de
Sobol nuevo.

**UI verificada en el navegador** (`streamlit run app.py`, Chrome vía
claude-in-chrome): el selector "Modelo de precio" cambia correctamente
entre AR(1) (default, VAN medio ≈USD 2,31M, P(VAN<0)≈18,8% a N=3.000) y
triangular (VAN medio ≈USD 1,29M, P(VAN<0)≈1,8% a N=3.000) -- ambos en
línea con los valores de la corrida de 10.000 simulaciones de la entrada
anterior. El histograma se ve visiblemente más angosto en triangular
(consistente con no tener memoria/persistencia de precio). El aviso de
"Sobol no refleja el modo triangular seleccionado" aparece correctamente
al cambiar de modo. Detectado de paso, **no corregido acá por estar fuera
de alcance** de este cambio: el markdown de P10/P50/P90 en la pestaña
"Distribución del VAN" (`st.markdown(f"**P10:** US$ {p10:,.0f} ...")`) se
renderiza mal cuando `p10` es negativo -- Streamlit interpreta el `$...$`
como delimitador de LaTeX y rompe el formato. Es un bug preexistente
(no introducido por este cambio), más visible ahora porque con AR(1) el
P10 da negativo más seguido.

### El motor escala TODO el CAPEX linealmente con hectáreas — probablemente incorrecto para varios ítems

**Nota 2026-09-24 (Fase B):** `capex.csv` y `CAPEX_INICIAL_USD_HA` se
resincronizaron con el plan de negocio 120 ha (ver "Resuelto" más abajo en
esta misma sección) — los montos e ítems de la tabla de abajo (base 25 ha,
total USD 1.129.013) están **desactualizados**. El diagnóstico de fondo
(qué ítems son fijos/lineales/sub-lineales) probablemente sigue siendo
válido conceptualmente, pero los números y hasta la clasificación de Pozo
de agua/Bombas cambiaron (ahora tienen precio fijo real, ya no son
`costeado=NO`). Releer esta auditoría contra el `capex.csv` nuevo antes de
citar cualquier número de acá.

Anotado el 2026-08-30 (Fase 4, auditoría de CAPEX pedida por Emilia).
**Hallazgo pendiente de resolver, NO verificado con datos reales del
proyecto.** La clasificación de abajo es mi mejor juicio técnico/agronómico
(Claude), no algo confirmado por Emilia ni por Facundo/Patricio. No se
cambió código todavía.

**Mecanismo actual (cómo `src/costos.py` llega a "USD/ha"):**

1. `CAPEX_INICIAL_USD_HA = 45_160.52` es una **constante hardcodeada**, no
   se lee `data/external/capex.csv` en runtime. El valor se calculó offline:
   suma de los `total_usd` de las 16 filas con `costeado=SI` de `capex.csv`
   = **USD 1.129.013,12**, dividida por **25 ha** (Fase I, la superficie que
   `data/external/README.md` fija como base del dataset financiero).
   1.129.013,12 / 25 = 45.160,52.
2. `ParametrosCostos.capex_inicial_ha` toma esa constante como default
   (src/costos.py:107).
3. La propiedad `ParametrosCostos.capex_inicial` (src/costos.py:159) hace
   `capex_inicial_ha * hectareas` — escala **lineal pura**, sin distinguir
   ítem por ítem. Comentario en el código: `# escala lineal con hectareas`.
4. `dataset_ml.py` y `sensibilidad.py` sólo multiplican `capex_inicial_ha`
   por `(1 + capex_extra_pct)` — un recargo porcentual, no cambia el
   supuesto de linealidad.

Consecuencia: 50 ha → 300 ha da exactamente 6x en `capex_inicial`. Y ya al
default de 50 ha, dividir por 25 la finca de 100 ha + la maquinaria "lumpy"
infla el CAPEX/ha.

**Clasificación tentativa de cada ítem de `capex.csv`** (`lineal` = crece
~proporcional a la superficie; `fijo` = no depende [mucho] de la superficie;
`escala` = crece con la superficie pero sub-proporcional / a saltos):

| Ítem (categoría) | total_usd | costeado | Clasif. | Razonamiento (1 línea) |
|---|---:|:---:|:---:|---|
| Finca (TIERRA) | 600.000 | SI | **fijo** ⚠ | Los 100 ha ya están comprados (README pto. 2): para cualquier proyecto ≤100 ha el costo de tierra es hundido y fijo; además hoy se divide por 25 una línea cotizada sobre 100 ha → USD/ha de tierra x4. *Requiere confirmar si los 100 ha están efectivamente pagados.* |
| Análisis de suelo (TIERRA) | 513,12 | SI | fijo | Un análisis compuesto de laboratorio cubre el campo; más ha suman algunos puntos de muestreo, no proporcional. |
| Análisis de agua (TIERRA) | 0 | NO | fijo | Un análisis por fuente de agua (pozo), no por ha plantada. |
| Desmonte / nivelación (TIERRA) | 0 | NO | lineal | Movimiento de suelo medido en USD/ha (la fuente usa `unidad=ha`); heterogeneidad del terreno agrega ruido. |
| Subsolado profundo (TIERRA) | 0 | NO | lineal | Labor de tractor a 80 cm, costo ≈ horas/ha × tarifa (`unidad=ha`). |
| Marcación (TIERRA) | 0 | NO | lineal | Marcar posiciones de planta escala con ha, pero la fuente dice que es inmaterial. |
| Pozo de agua perforación x2 (RIEGO) | 0 | NO | **escala** ⚠ | La capacidad (L/s) de un pozo cubre un rango de ha; se agrega un 2º pozo recién al cruzar ese umbral (la fuente ya prevé 2). *Requiere el estudio hidrogeológico real para saber ha/pozo.* |
| Bombas y tablero eléctrico x2 (RIEGO) | 0 | NO | escala ⚠ | Dimensionadas a la capacidad del pozo/bloque de riego; saltan con el nº de bombas. Atado al nº de pozos. |
| Filtros y fertilizadores (RIEGO) | 0 | NO | escala ⚠ | Un cabezal de filtrado tiene caudal máximo que cubre un rango de ha; se suman equipos a saltos. Parte proporcional si se sobredimensiona el cabezal. |
| Tuberías + laterales + goteros (RIEGO) | 0 | NO | lineal | Longitud de tubería y nº de goteros ≈ proporcionales a superficie y nº de plantas (`unidad=ha`, 2 goteros/planta); las primarias tienen leve economía de escala. |
| Represa / cisterna 5.000 m³ (RIEGO) | 0 | NO | escala ⚠ | El volumen necesario crece con ha, pero la obra civil de un reservorio escala sub-lineal (USD/m³ baja con el tamaño). *Sin fuente de precio.* |
| Plantas hembra Kerman (PLANTAS) | 310.500 | SI | **lineal** | Densidad de plantación (plantas/ha) fija → nº de plantas y costo proporcionales a la superficie. |
| Plantas macho Peters/Randy (PLANTAS) | 27.000 | SI | **lineal** | Proporción de polinizadores (~8-10 % de hembras) fija → escala con ha. |
| Tutores caña/fibra (PLANTAS) | 7.500 | SI | lineal | Un tutor por árbol joven → escala con el nº de plantas / ha. |
| Tractor 90 HP (MAQUINARIA) | 55.000 | SI | **fijo** en el rango ⚠ | Un tractor cubre ~100-150 ha de tareas de monte; recién se compra un 2º al superar su capacidad de trabajo. En 25-100 ha, 1 unidad. |
| Pulverizadora turbina 1000 L (MAQUINARIA) | 12.000 | SI | fijo en el rango ⚠ | Cubre muchas ha por ventana de pulverización; 2ª unidad sólo a gran escala. |
| Subsolador 3 cuerpos (MAQUINARIA) | 4.000 | SI | fijo | Un implemento sirve a toda la operación dentro de un rango amplio. |
| Rastra 16 discos (MAQUINARIA) | 3.800 | SI | fijo | Ídem: implemento único. |
| Desmalezadora 1.5 m (MAQUINARIA) | 4.200 | SI | fijo | Ídem: implemento único; quizá 2º a gran escala. |
| Arado de discos (MAQUINARIA) | 3.500 | SI | fijo | Ídem: implemento único. |
| Paneles solares (INFRA) | 0 | NO | escala ⚠ | kW instalados ≈ demanda de bombeo ≈ ha regadas → casi lineal, con economía de escala en instalación. *La familia lo está cotizando.* |
| Galpón herramientas 200 m² (INFRA) | 50.000 | SI | escala ⚠ | 200 m² sirven a un rango de ha; a más escala el área crece sub-proporcional y el USD/m² es ~plano. En 25-100 ha, 1 galpón. |
| Sistema eléctrico finca (INFRA) | 15.000 | SI | fijo en el rango ⚠ | El costo de la línea trifásica depende sobre todo de la distancia a la red, no de las ha; los tableros escalan algo con la carga. |
| Camino interno ripio 3 km (INFRA) | 12.000 | SI | escala | La longitud de caminos crece con el área como ~√área (se atraviesa el predio), no lineal. |
| Alambrado perimetral 8 km (INFRA) | 12.000 | SI | **escala** | El perímetro escala como ~√área: duplicar la superficie → perímetro ×1,41, no ×2. Sub-lineal clásico. |
| Red antigranizo (INFRA) | 0 | NO | lineal | Malla + postes son estructura por ha (`unidad=ha`). Opcional. |
| Oficina/vivienda encargado (INFRA) | 12.000 | SI | fijo | Un módulo prefabricado independiente de las ha en el rango; quizá 2ª vivienda a muy gran escala. |
| Software de gestión agrícola (TECNOLOGIA) | 0 | NO | fijo ⚠ | Licencia por finca/usuario, no por ha (algunos SaaS cobran por ha). "No indispensable". |
| Estación meteorológica (TECNOLOGIA) | 0 | NO | fijo | Una estación cubre la finca / microclima; 2ª sólo para sitios muy grandes o heterogéneos. |
| Sitio web e-commerce (TECNOLOGIA) | 0 | NO | fijo | Totalmente independiente de las ha; "se haría internamente". |

**Peso de cada clase dentro de los USD 1.129.013 costeados (los que hoy escalan lineal):**

| Clase | Ítems | USD | % del CAPEX costeado |
|---|---|---:|---:|
| Genuinamente lineal | plantas hembra + macho + tutores | 345.000 | ~30,6 % |
| Tierra (fijo/hundido para ≤100 ha, hoy mal basado a /25) | finca | 600.000 | ~53,1 % |
| Fijo / "lumpy" (maquinaria + edificios) | tractor, pulverizadora, 4 implementos, análisis suelo, sist. eléctrico, oficina | 110.013 | ~9,7 % |
| Economía de escala | galpón | 50.000 | ~4,4 % |
| Sub-lineal (~√área) | camino interno + alambrado | 24.000 | ~2,1 % |

Es decir: **sólo ~31 % del CAPEX costeado es realmente lineal con la
superficie.** El ~53 % es tierra (probablemente fija en el rango de ha del
proyecto) y el ~16 % restante es fijo/lumpy o sub-lineal. Escalar el total
×6 de 50 a 300 ha sobreestima fuerte el CAPEX a gran escala; y dividir por
25 la finca de 100 ha + la maquinaria lumpy ya sobreestima el CAPEX/ha al
default de 50 ha. Por debajo de 25 ha, la linealidad subestima (los costos
fijos no se achican).

**Qué haría falta para resolverlo (no hacerlo ahora, esperar decisión de Emilia):**
separar `capex.csv` en un componente fijo (USD absolutos, no USD/ha), uno
lineal (USD/ha × ha) y uno con función de escala (p. ej. escalones para
pozos/tractor, √área para perímetro), y decidir con Facundo/Patricio los
umbrales reales (ha por pozo, ha por tractor, si los 100 ha ya están
pagados). Mientras tanto, la simulación a ≠25 ha arrastra este sesgo.

---

## Plan de implementación

### Paso 1 — módulo de costos (empezar por acá)

**Estado: completado (2026-07-04).**

Crear `src/costos.py` con una dataclass `ParametrosCostos` y actualizar `src/monte_carlo.py` para que el VAN se calcule sobre el flujo de caja neto, no sobre los ingresos brutos.

El flujo de cada año sería:
- año 0: egresa la inversión inicial
- años 1 a 5: solo costos fijos (no hay producción todavía)
- años 6 a 20: ingresos - costos fijos - costos variables

El resultado esperado es tener `van_neto_usd` en lugar de `van_acumulado_usd`, más la TIR y el año de recupero.

### Paso 2 — variables antitéticas

**Estado: completado (2026-07-07).**

En `src/monte_carlo.py` agregar una función `run_monte_carlo_antitetico()`. La idea es simple: generar la mitad de las simulaciones con U y la otra mitad con 1-U, apilarlas y comparar la varianza del estimador resultante contra el Monte Carlo estándar con el mismo N.

### Paso 3 — análisis de sensibilidad

**Estado: completado (2026-07-07).** El notebook terminó llamándose
`notebooks/03_sensibilidad_sobol.ipynb` (no `02_sensibilidad.ipynb` como decía
originalmente acá) y por ahora solo tiene los índices de Sobol, sin tornado
chart local de un parámetro a la vez — el tornado chart que sí se hizo es de
los índices ST de Sobol ordenados, que cumple el mismo propósito visual.

Nuevo notebook `notebooks/02_sensibilidad.ipynb`:
- primero el tornado chart (análisis local, un parámetro a la vez)
- después los índices de Sobol con SALib (análisis global, captura interacciones entre variables)

### Paso 4 — inferencia Bayesiana con PyMC

Nuevo notebook `notebooks/03_inferencia_bayesiana.ipynb`.

El objetivo es reemplazar los supuestos ad hoc de los parámetros más inciertos por estimaciones con MCMC. Las candidatas:
- los tres puntos de la función de transferencia de frío
- los parámetros de transición de la cadena de Markov de vecería

Si se consiguen datos de más de una finca, se puede hacer un modelo jerárquico (pooling parcial). Eso sería el punto más sólido de la tesis desde el lado de Ciencia de Datos. Librería: pymc >= 5.0

### Paso 5 — SDE para trayectoria de biomasa (opcional, si da el tiempo)

Modelar el crecimiento del fruto como un proceso de Wiener geométrico donde la deriva depende del GDD calculado en el Módulo 0. Se resuelve numéricamente con el esquema de Euler-Maruyama. Conecta el análisis climático con el rendimiento de forma continua en lugar de puntual.

### Paso 6 — break-even y análisis de riesgo

- Probabilidad de VAN < 0 por escenario
- Distribución del año en que el VAN acumulado cruza cero
- Probabilidad de recuperar la inversión antes del año 12, 15 y 20
- Precio mínimo de venta para que el proyecto sea viable dado un escenario climático específico

Avance (2026-11-19, caso venta en verde, determinístico):
`scripts/palancas_van_cero.py` → `outputs/palancas_van_cero.csv`. Ninguna
palanca de costos sola lleva el VAN a 0 (−99 % de CAPEX: VAN −668k; −100 %
de OPEX: −118k); TIR real 1,42 %; precio en verde para VAN = 0: 9,52 USD/kg
(7,39 con −50 % de CAPEX). Exposición máxima de caja: 40.144 USD/ha.

### Cambio de caso base: venta en seco con cáscara (2026-11-19, rama `caso-base-seco`)

La finca vende SECO con cáscara: Supuestos B78 = 0, conversión B71 = 1,00
(los 3.000 kg/ha ya son secos), precio al productor apagado (B72 = 0;
los precios del bloque 6 ya son al productor: 5 / 7 / 9 USD/kg seco,
planos años 7-20) y maquila de pelado y secado activa (0,40 USD/kg seco).
VAN determinístico: base −1.487.137,36, pesimista −2.512.883,25, optimista
−468.952,76 (TIR base 9,15 %). Monte Carlo (10.000, niveles): VAN medio
base −1,47 M, P(VAN<0) 96 % (pesimista 100 %, optimista 71 %). El precio
explica ~79 % de la varianza del VAN. La venta en verde queda como
alternativa (sus VAN no cambian). Los análisis de palancas y tipo de cambio
real y los Sobol guardados son del caso en verde.

### Corrección definitiva del caso base: venta en verde a la procesadora (2026-11-20, rama `base-verde-procesadora`)

Confirmado con el asesor: la finca vende el pistacho RECIÉN COSECHADO, con
pelón, a la procesadora; no lo procesa. Reemplaza el caso seco del
2026-11-19, que queda como alternativa.

- **Excel** (COM, solo valores y textos): Supuestos B78 = 1; precios en
  verde del bloque 9 planos años 7-20 en 2,5 / 4 / 5,5 USD/kg verde (el
  optimista bajó de 6 a 5,5). La maquila queda en 0 por la fórmula
  existente (OPEX!E49 × IF(B78 = 1; 0; 1)); la tarifa de 0,40 USD/kg seco se
  conserva como insumo de la alternativa en seco. Etiquetas de rendimiento
  en kg verdes; bloques 6 y 8 marcados como alternativa. VAN de control:
  base −2.836.458,08, pesimista −3.713.633,54, optimista −2.045.189,20 (TIR
  base 1,42 %). Tests de consistencia: verde por defecto, seco como
  alternativa (sus VAN no cambian).
- **Precio bayesiano en verde:** `MEDIAS_PARIDAD` en
  `src/precio_bayesiano.py` (verde 2,5 / 5,5; seco 5 / 9), mismo desvío
  0,10 y misma posterior de (phi, sigma). w = 1 / 0,5 / 0 → E[mu] = 2,5 / 4 /
  5,5. El motor completa `venta_verde` desde `ParametrosCostos` (igual que
  el AR(1)); base de precio distinta de la de los costos → error.
- **Monte Carlo** (`outputs/tabla_mc_escenarios.csv`, 10.000): VAN medio
  base −2,84 M (niveles) / −2,90 M (bayesiano); P(VAN<0) 100 % en el base
  con niveles, 99 % con el bayesiano; optimista 98-100 %. CVaR 10 % base
  −3,66 M (niveles) a −4,51 M (bayesiano + TCR). Precio de equilibrio
  operativo del año 12 ≈ 2,29 USD/kg verde. Descomposición de varianza
  (base): precio 72 %, OPEX 12 %, plantas 8 %, clima 4-6 %, vecería 3 %.
- **Grilla** (`outputs/grilla_viabilidad_verde.csv`, 2-8 USD/kg verde ×
  2.000-5.000 kg/ha, 5.000 simulaciones por celda): el VAN mediano pasa a
  positivo recién con ~30.000 USD/ha de ingreso bruto a plena producción
  (7,5 × 4.000, 6 × 5.000, 8 × 3.750). Con 3.000 kg/ha, P(VAN<0) ≥ 81 %
  incluso a 8 USD/kg.
- **Sobol bayesiano** (mismo diseño: 7 variables, 120 ha, n_base = 256).
  ST del VAN medio: w 0,68 (±0,10), factor_ars 0,22 (±0,04), CAPEX 0,08,
  tasa 0,08 (en seco: w 0,56, tasa 0,32, factor_ars 0,13). ST del CVaR 10
  %: factor_ars 0,42 (±0,07), w 0,27 (±0,06), tasa 0,18 (±0,03), CAPEX
  0,14. La tasa pierde peso en el VAN medio porque en verde hay mucho
  menos ingreso futuro que descontar; gana en el CVaR porque en la cola
  los flujos son negativos casi todos los años.
- `scripts/palancas_van_cero.py` y `scripts/tipo_cambio_real.py` siguen
  fijados en verde con el escenario base (precio 4, sin cambios): sus
  outputs siguen valiendo.

**Sustitutos y figuras en verde (2026-11-23, rama `tesis-figuras-verde`).**
Dataset LHS regenerado con el caso verde (2.400 train + 600 test, LHS
independientes, 1.000 simulaciones por punto). R² / RMSE / MAE en test:
VAN medio, RF 0,9756 / 174.267 / 132.219 USD y LightGBM 0,9927 / 95.611 /
73.216 USD; P(VAN<0), RF 0,8687 / 0,0124 / 0,0030 y LightGBM 0,9078 /
0,0104 / 0,0035. El R² de P(VAN<0) baja (antes ~0,97-0,98) porque la
métrica satura: vale 1 en casi todo el espacio (media 0,999 en el base, 1
en el pesimista) y su varianza es mínima; el error absoluto es chico. En
el RF del VAN medio la variable más importante pasa a ser `hectareas`
(0,38): con VAN negativo, más superficie escala la pérdida. Figuras a 300
dpi en `outputs/figuras/` (`scripts/figuras_tesis.py`): mapa de calor de
P(VAN<0) de la grilla y tornado de Sobol bayesiano (VAN medio y CVaR 10 %).
VAN determinístico del caso base verde según el tratamiento fiscal:
quebrantos sí −2.836.458,08 (TIR 1,42 %), sin quebrantos −2.946.760,77
(0,73 %), quebrantos + activación del OPEX pre-productivo −2.818.954,11
(1,67 %), sin quebrantos + activación −2.891.846,60 (1,23 %).

### Revisión del director (2026-12-03, rama `revision-director`)

Semilla 42 y 10.000 simulaciones antitéticas salvo indicación.

- **Prior de mu:** paridades 2,5 (exportación) y 4,0 (importación) USD/kg
  verde, desvío log 0,10 (antes 2,5 / 5,5); en seco 5 / 7. Regímenes:
  exportador w = 1 (E[mu] 2,5), mixto 0,5 (3,25), importador 0 (4,0); los
  nombres del Excel se mapean pesimista = exportador, base = mixto,
  optimista = importador. El AR(1) determinístico sigue en 2,5 / 4 / 5,5 (5,5
  = "mercado protegido"). Nuevas opciones: `phi_fijo` / `sigma_fijo`,
  `ParametrosMC.desplazamiento_cosecha` (-1/0/+1, solo bayesiano; el OPEX
  sigue el calendario del Excel), fuente fija `"tcr"`, `capex_factor = 0`.
- **Tabla 9** (`scripts/tabla9_bayes.py`, `outputs/tabla9_bayes.csv`): con
  mu = 4 el VAN medio casi no cambia entre AR(1), mediana y posterior
  (−2,85 M); la incertidumbre de phi y sigma abre la dispersión (desvío
  512k → 564k → 635k; CVaR 10 % −3,69 → −3,74 → −3,85 M) y la del nivel
  dentro del régimen importador la abre un poco más (670k, CVaR −3,90 M). La
  mezcla mueve la media: mixto −3,29 M, exportador −3,72 M. TCR suma
  ~60-70k de desvío y ~150-190k al CVaR. P(VAN<0) ≥ 99,8 % en todas.
- **Predictiva** (P95/P5 del precio, año 20): AR(1) 2,34; mediana 2,55;
  posterior 2,92; importador 3,10; mixto 3,86; exportador 3,10. Figura
  `10_fan_chart_ar_vs_bayesiano.png`.
- **Sobol** (`analizar_sobol_revision`, 8 variables, tasa 14,23 % y 120 ha
  fijas, n_base 256, bootstrap 100): ST del VAN medio: rendimiento 0,32,
  TCR 0,22, desplazamiento de cosecha 0,18, w 0,17, CAPEX 0,16; kappas y
  vecería ≈ 0. ST del CVaR 10 %: TCR 0,39, CAPEX 0,26, rendimiento 0,19,
  cosecha 0,11, w 0,09. ΣS1 0,94-0,95.
- **Sustitutos** (2.400 / 600 LHS independientes): LightGBM gana (R² test
  0,993 en VAN medio y CVaR; RMSE 57k y 45k). Permutación y ST dan el mismo
  ranking. Sobol con N = 2^14 sobre LightGBM reproduce el directo (diferencias
  ≤ 0,02). **Frontera:** el VAN medio es negativo en TODO el dominio (máximo
  del dataset −1,10 M; con el resto en su extremo favorable −1,17 M en la
  grilla w × rendimiento): no hay curva VAN = 0 ni CVaR = 0 dentro de
  2.000-4.000 kg/ha con E[mu] ≤ 4.
- **Varianza** (bayes importador + TCR): al quitar / sola: precio 0,71 /
  0,71, TCR 0,16 / 0,16, OPEX 0,07 / 0,06, plantas 0,04 / 0,04, clima 0,02
  / 0,03, vecería 0,01 / 0,01; sumas 1,015 / 1,007 (AR: 1,000 / 1,007).
- **Cotas:** CAPEX −100 % VAN −645.967 (TIR 7,8 %); OPEX −100 % −117.892.
- **Secado** (`scripts/secado.py`): conversión 0,50 / 0,43 / 0,33 → VAN
  −3,24 / −3,51 / −3,92 M, TIR −2,4 / −6,0 / −16,0 %, precio seco para VAN =
  0: 19,45 / 22,55 / 29,26 USD/kg seco.
- **Excel, B71 = 0,50** (2026-12-04): la conversión verde → seco de la
  alternativa en seco pasa de 1,00 (kg verdes leídos como secos) a 0,50
  (2:1, extremo favorable; rango 0,33-0,50), con nota en la celda. VAN de la
  alternativa en seco (Excel = motor): base −3.237.445,66 (TIR −2,37 %),
  pesimista −3.843.632,63, optimista −2.671.993,39 (antes −1,49 / −2,51 /
  −0,47 M). El caso base en verde no cambia (−2.836.458,08).
- **Sobol con umbral de frío y tendencia** (2026-12-04): los kappa de frío y
  calor (ST ≈ 0: ruido independiente año a año, no mueve la media del
  factor) se reemplazan por el umbral sin penalidad de frío, Uniforme(720;
  1.015) h < 7 °C mayo-septiembre (piso 47 porciones, Calvo et al. 2024,
  INTA; techo 58 porciones, Pope 2014 en Ferguson; relación del sitio
  horas = −518,8 + 26,42 × porciones, r 0,69, `scripts/porciones_frio.py`),
  con el severo a −200 h y SIN renormalizar el rendimiento ideal, y por la
  pendiente de la tendencia de frío, Uniforme(−11,92; +3,82) h/año (calor
  sin tendencia). ST VAN medio: rendimiento 0,32, TCR 0,20, cosecha 0,19, w
  0,17, CAPEX 0,15, umbral 0,014, tendencia 0,009. ST CVaR: TCR 0,37, CAPEX
  0,25, rendimiento 0,20, cosecha 0,12, w 0,10, umbral 0,010, tendencia
  0,006. LightGBM R² 0,991 / 0,992. Frontera: VAN medio < 0 en todo el
  dominio; máximo −2,27 M (central, umbral 998,7 h) y −1,01 M (favorable,
  umbral 720 h, tendencia +3,82); dataset LHS: máximo −1,17 M.

### Paso 7 — próximos pasos (anotados 2026-11-19, sin implementar)

1. **Precio bayesiano** (pedido de Ezequiel). Poner priors sobre los
   parámetros del AR(1) del precio en verde: `phi` (persistencia), `sigma`
   (volatilidad) y el nivel de largo plazo al que revierte. Estimar la
   posterior con PyMC y propagarla al Monte Carlo (cada simulación sortea
   sus parámetros de la posterior), en lugar de usar valores puntuales.
   Ver también "Inferencia bayesiana pendiente" y Paso 4.
   **Implementado (2026-11-19, rama `precio-bayesiano`)** con las
   decisiones del equipo: `src/precio_bayesiano.py`, `modo_precio=
   "bayesiano"`. (phi, sigma) de la posterior del AR(1) sobre FRED real
   1991-2026 sin tendencia, prior phi ~ U(0, 1] y sigma ~ HalfNormal(0,3),
   muestreada en forma exacta (conjugada + SIR, sin PyMC;
   `scripts/calibrar_precio_bayesiano.py` →
   `data/processed/posterior_precio.parquet`): phi mediana 0,869, IC90
   [0,73; 0,98], P(phi > 0,95) = 13 %; sigma mediana 0,142. Nivel mu:
   mezcla de lognormales centradas en la media 5 (exportación) y 9
   (importación), desvío log 0,10; escenarios = pesos fijos (pesimista w =
   1, base 0,5, optimista 0 → E[mu] = 5 / 7 / 9, igual que el Excel).
   Arranque x_0 = 0. Prueba predictiva y sensibilidad a w en
   `scripts/precio_bayesiano_predictiva.py`: P95/P5 del precio en el año 20
   = 3,1 con w = 1 o 0 (AR(1) niveles 2,4; retornos 5,6; histórico FRED
   2,4), 4,3 con la mezcla 50/50. Sensibilidad (base, 10.000): VAN medio
   −0,46 M (w = 0) a −2,54 M (w = 1), P(VAN<0) 69 % a 99 %; con w = 0,5,
   −1,49 M y 84 %.
   **Sobol bayesiano (2026-11-19):** `analizar_sobol_bayes()` en
   `src/sensibilidad.py`, una sola corrida (el escenario solo fija w, así
   que w se barre en [0, 1]), 7 variables, 120 ha fijas, n_base = 256
   (2.304 evaluaciones × 1.000 simulaciones), VAN medio y CVaR 10 % de las
   mismas evaluaciones → `data/processed/sobol_indices_bayes.parquet`.
   ST sobre el VAN medio: w 0,56 (±0,09), tasa 0,32 (±0,06), factor_ars
   0,13 (±0,02), recargo de CAPEX 0,04; clima y vecería ≈ 0. ST sobre el
   CVaR 10 %: w 0,44 (±0,08), factor_ars 0,42 (±0,07), CAPEX 0,13, tasa
   0,04. Modelo casi aditivo (ΣS1 ≈ 0,97-0,98).
2. **Tipo de cambio real como variable estocástica.** Implementado como
   `ParametrosCostos.factor_ars` (2026-11-19): shock permanente sobre los
   costos en pesos según `moneda_pago` (CAPEX, OPEX, sueldos y maquila),
   barrido en Sobol en [0,8; 1,2]. Falta, si se quiere, sortearlo por
   simulación dentro del Monte Carlo (hoy es un parámetro). Un `factor_ars` que
   multiplique los costos en pesos expresados en USD, en CAPEX y OPEX,
   usando la columna `moneda_pago` de `data/modelo_v2/{capex,opex}.csv`
   (hoy ningún cálculo la lee). Referencia determinística ya calculada en
   `scripts/tipo_cambio_real.py`: el 21 % del CAPEX y el 73 % del OPEX
   operativo son en pesos (48 puntos son sueldos); con ±20 % el VAN se
   mueve unos ±500k. Definir el proceso (nivel por simulación o AR(1)
   anual) y el rango con datos de TCR del BCRA.
3. **Correr Sobol una sola vez con los dos cambios** (con hectáreas fija en
   120, como `comparar_sensibilidad_ha_fija()`, y `factor_ars` como
   variable nueva). Aprovechar esa corrida para pasar a `n_base = 256`
   (ver "Pendiente para la corrida final: Sobol con n_base = 256").
4. **Regenerar el Sobol de riesgo con otra métrica.**
   `data/processed/sobol_indices_riesgo.parquet` es del 2026-11-04 (caso
   anterior a la venta en verde) y usa P(VAN<0) como métrica. Con venta en
   verde P(VAN<0) ≈ 100 % en casi todo el espacio de parámetros, así que no
   discrimina: la varianza de la métrica es casi nula y los índices quedan
   dominados por ruido. Usar en su lugar el **CVaR 10 %** (promedio del VAN
   en el 10 % peor de las simulaciones) o el **desvío estándar del VAN**,
   agregando la métrica a `_METRICAS_VALIDAS` en `src/sensibilidad.py`.
   Correrlo en la misma pasada que el punto 3.

---

## Limitaciones

Para el capítulo de limitaciones de la tesis.

### Amortización del costo de implantación fuera del horizonte (sensibilidad de activación)

En la sensibilidad "activar OPEX pre-productivo como costo de implantación"
(Supuestos!B66 = 1), el OPEX de los años 1-6 (2.272.849 USD en el
determinístico) se amortiza en 20 años desde el año 7. El horizonte de
evaluación termina en el año 20, así que solo entran 14 cuotas. Las 6
restantes (años 21-26), unos **682k USD**, quedan fuera del horizonte y
nunca se deducen de Ganancias.

En una finca que sigue operando después del año 20, esas cuotas se usarían
igual. El modelo no las computa: no hay valor terminal por flujos
posteriores al año 20, y el valor residual es solo la tierra. Por eso la
sensibilidad de activación **subestima** algo el VAN, y la penalización de
activar frente al caso base (−50k determinístico) está en parte inflada por
el corte del horizonte.

### El motor no penaliza el exceso de calor

Decisión (2026-11-09): queda como limitación, no se modela. El factor de
calor solo penaliza la falta de acumulación térmica (veranos más frescos
que la media histórica, 29,42 °C) y vale 1 en cualquier verano igual o más
cálido. La bibliografía del notebook 00 marca daño por encima de 38-40 °C
en la apertura de cáscara (frutos vacíos, menor calibre). Con la serie
ERA5-Land sin corregir los días > 38 °C parecían raros (0,3 por verano, sin
tendencia), pero el escenario de estrés climático no captura daño por
calor: en él calentar suma
levemente, y el riesgo que se reporta es el del frío.

Con la tmax corrida al nivel de las normales SMN (rama `clima-niveles`)
los días > 38 °C son ~3 por verano y crecientes (0,3 sin corregir), así
que el efecto omitido es mayor de lo que sugería la serie cruda. La tmax
corregida del notebook 00 deja la base para calibrar una futura penalidad
por exceso de calor (días > 38-40 °C o rachas).

---

## Estructura de capítulos (borrador)

- Capítulo 1: introducción, contexto del cultivo en Argentina, justificación del modelo de negocio, objetivos
- Capítulo 2: análisis agroclimático histórico (Módulo 0, ya hecho)
  - datos y fuente ERA5-Land
  - régimen térmico estival
  - acumulación de frío invernal
  - balance hídrico y aridez
  - ingeniería de variables
  - síntesis agronómica
- Capítulo 3: modelo de simulación probabilística (Módulo 1, extender)
  - estructura del Monte Carlo
  - variables estocásticas y distribuciones
  - modelo de precio con memoria: AR(1) sobre retornos log, datos y fuente FRED (serie `WPU01190106`, PPI mensual, BLS)
  - reducción de varianza con variables antitéticas
  - módulo de costos y VAN neto
  - análisis de sensibilidad con índices de Sobol
  - break-even y análisis de riesgo
- Capítulo 4: inferencia Bayesiana (Módulo 3, nuevo)
  - calibración de la función de transferencia de frío
  - estimación de parámetros de vecería
  - modelo jerárquico si se tienen datos de otras fincas
- Capítulo 5 (opcional): SDE para trayectoria de biomasa
- Capítulo 6: conclusiones y trabajo futuro

---

## Técnicas del programa de la materia y dónde van

- Monte Carlo + estimación E[g(X)] — ya está en el Módulo 1
- Variables antitéticas — Paso 2
- Metropolis-Hastings / MCMC — Paso 4
- Modelo Bayesiano Jerárquico — Paso 4, si hay datos de otras fincas
- SDE + Euler-Maruyama — Paso 5
- Optimización Bayesiana con Procesos Gaussianos — no prioritario, si sobra tiempo
- Reinforcement Learning — no recomendado para esta tesis, el riesgo metodológico es alto sin datos de validación

---

## Librerías que hay que agregar a requirements.txt

- pymc >= 5.0 — inferencia Bayesiana
- arviz >= 0.17 — visualización de distribuciones posterior

SALib ya está agregado (`SALib==1.4.8`, fijado a esa versión porque 1.5.x exige `numpy>=2.0`).

---

## Cosas que no hay que olvidar

- Agregar el .gitignore (hay un archivo sin commitear)
- Citar todas las referencias bibliográficas de los parámetros antes de la defensa (ver sección de problemas)
- Aclarar en el texto de la tesis que el VAN no incluye impuestos ni financiamiento
- La curva de producción por año (del 1 al 20) también necesita una referencia o aclarar que es un supuesto del modelo
- CAPEX parcialmente cotizado: de 30 ítems en data/external/capex.csv, 16
  tienen fuente real (columna costeado=SI, suman ~USD 1.129.013) y 14 siguen
  sin cotizar (costeado=NO). Los ítems faltantes se completan con estimaciones
  web de distinta confianza en data/external/capex_estimaciones_web.csv
  (algunas "media", otras "baja"/"muy baja", una directamente "sin_dato" -- la
  represa/cisterna). Los VAN citados en este documento y en el repo son
  PROVISORIOS hasta cerrar la cotización completa. `capex_extra_pct` (barrido
  en Sobol y en el dataset ML) existe justamente para representar esta
  incertidumbre, pero no reemplaza tener el dato real. Antes de escribir
  números finales en el documento de tesis (no solo en el repo), correr de
  nuevo el pipeline completo (dataset_ml.py + entrenar_modelo.py) con el CAPEX
  cerrado.

---

Última actualización: 2026-08-26
