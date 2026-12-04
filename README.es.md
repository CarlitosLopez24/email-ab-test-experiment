# Experimento A/B/n de email marketing: ¿qué campaña vale la pena enviar?

**Caso de portafolio · Carlos Eduardo López Urbais · Diciembre 2026** · [English version](README.md)

Análisis de un experimento aleatorizado real con **64.000 clientes de una tienda minorista**: un tercio recibió un
email con productos de hombre, un tercio un email con productos de mujer y un tercio no recibió nada (control). El
objetivo es decidir qué campaña enviar, a quién y si es rentable, con un plan de análisis definido de antemano y
estadística honesta.

**Stack:** Python · pandas · SciPy · statsmodels · matplotlib

## Resultados clave

| | |
|---|---|
| Revisión de la aleatorización | Sin desbalance en el tamaño de los grupos (SRM, χ² p = 0,90); covariables balanceadas (máx. \|SMD\| = 0,014; prueba conjunta p = 0,89) |
| Email de hombre vs control | Conversión **0,57 % → 1,25 %** (+0,68 pp, IC 95 % 0,50 a 0,86, p de Holm < 0,001); gasto por cliente **US$0,65 → US$1,42** (+US$0,77, IC bootstrap 0,49 a 1,05) |
| Email de mujer vs control | Conversión +0,31 pp (IC 0,15 a 0,47); gasto +US$0,42 por cliente (IC 0,17 a 0,69) |
| Hombre vs mujer | Gana el de hombre en la comparación directa: +0,37 pp de conversión (p de Holm < 0,001) y +US$0,35 de gasto por cliente (p = 0,03) |
| Potencia | Con ~21.300 clientes por grupo se detecta una mejora de +0,24 pp en conversión con 80 % de potencia, al alfa de Holm más estricto |
| Segmentos (exploratorio) | El email de mujer **no** mueve la conversión de quienes solo compraron productos de hombre (+0,06 pp, IC −0,15 a 0,28); el de hombre funciona en todos los segmentos (p de interacción = 0,008) |
| Impacto de negocio | Email de hombre: **+US$770 de ingreso por cada 1.000 emails**; entre US$211 y US$380 de utilidad bruta adicional por cada 1.000, según los supuestos de margen y costo |
| Recomendación | Enviar el email de hombre a toda la base; no enviar el de mujer a quienes solo compran productos de hombre; confirmar con una prueba de focalización |

## Plan de análisis (definido antes de mirar los resultados)

- **Aleatorización:** prueba de SRM y balance de covariables (diferencias estandarizadas y prueba conjunta multinomial).
- **Métricas:** conversión (primaria), visita y gasto por cliente (secundarias), por intención de tratar.
- **Comparaciones:** hombre vs control, mujer vs control y hombre vs mujer, con **corrección de Holm** por métrica.
- **Inferencia:** pruebas z de dos proporciones con IC del 95 %; para el gasto, prueba de Welch e IC por **bootstrap**
  (4.000 remuestreos), porque la distribución es muy asimétrica.
- **Potencia:** efecto mínimo detectable con la muestra disponible y muestra necesaria para efectos menores.
- **Reducción de varianza:** ajuste por covariables previas al experimento (la idea detrás de CUPED).
- **Heterogeneidad:** efectos por historial de compra, reportados como exploratorios.

## Resultados

![Resultados por grupo](figs/fig03_results_by_arm.png)

| Métrica | Comparación | Tratamiento | Referencia | Diferencia (IC 95 %) | Mejora relativa | p de Holm |
|---|---|---|---|---|---|---|
| Conversión | Hombre vs control | 1,25 % | 0,57 % | +0,68 pp (0,50 a 0,86) | +119 % | < 0,001 |
| Conversión | Mujer vs control | 0,88 % | 0,57 % | +0,31 pp (0,15 a 0,47) | +54 % | < 0,001 |
| Conversión | Hombre vs mujer | 1,25 % | 0,88 % | +0,37 pp (0,17 a 0,56) | +42 % | < 0,001 |
| Visita | Hombre vs control | 18,3 % | 10,6 % | +7,7 pp (7,0 a 8,3) | +72 % | < 0,001 |
| Visita | Mujer vs control | 15,1 % | 10,6 % | +4,5 pp (3,9 a 5,2) | +43 % | < 0,001 |
| Gasto por cliente | Hombre vs control | US$1,42 | US$0,65 | +US$0,77 (0,49 a 1,05) | +118 % | < 0,001 |
| Gasto por cliente | Mujer vs control | US$1,08 | US$0,65 | +US$0,42 (0,17 a 0,69) | +65 % | 0,002 |
| Gasto por cliente | Hombre vs mujer | US$1,42 | US$1,08 | +US$0,35 (0,04 a 0,66) | +32 % | 0,03 |

**Potencia.** Con 21.306 clientes por grupo y una conversión base de 0,57 %, el experimento detecta una mejora de
+0,24 pp (+41 % relativo) con 80 % de potencia al alfa de Holm más estricto (0,05/3). Para detectar +0,1 pp habrían
hecho falta unos 129.000 clientes por grupo.

**Ajuste por covariables.** No cambia los efectos, como se espera en un experimento bien aleatorizado, y reduce la
varianza solo ≈0,2 %: lo que el cliente hizo el último año predice muy poco si compra en una ventana de dos semanas.
El ajuste tipo CUPED solo ayuda cuando la covariable está muy correlacionada con la métrica.

## ¿A quién enviarle qué? (exploratorio)

![Efectos por historial de compra](figs/fig04_heterogeneity.png)

- **Solo compraron productos de hombre:** el email de hombre sube la conversión +0,60 pp; el de mujer no mueve nada
  medible (+0,06 pp, IC −0,15 a 0,28).
- **Solo compraron productos de mujer:** los dos emails funcionan parecido (+0,57 pp y +0,51 pp).
- **Compraron ambos:** el email de hombre tiene el mayor efecto (+1,50 pp), con muestra más pequeña (~2.100 por grupo).

La diferencia entre segmentos es significativa para conversión (prueba de interacción de Wald, p = 0,008) pero no
para gasto (p = 0,14). Son resultados por subgrupo posteriores al experimento: sugieren una regla de focalización
que hay que confirmar con su propio experimento antes de implementarla.

## Impacto de negocio

Los datos no traen margen ni costo de envío, así que los escenarios explicitan esos dos **supuestos**: margen bruto
del 30 % o 50 %, y US$5 o US$20 por cada 1.000 emails.

| Campaña | Ingreso adicional por 1.000 emails | Utilidad bruta adicional por 1.000 emails (rango de escenarios) |
|---|---|---|
| Email de hombre | US$770 (IC 490 a 1.052) | US$211 a US$380 |
| Email de mujer | US$424 (IC 173 a 690) | US$107 a US$207 |

Incluso en el extremo inferior del intervalo y en el escenario menos favorable (margen del 30 %, US$20 por 1.000),
las dos campañas siguen siendo rentables: US$127 y US$32 por cada 1.000 emails.

## Recomendación

1. **Enviar el email de hombre a toda la base:** gana en todas las métricas, contra el control y contra el de mujer,
   y funciona en todos los segmentos.
2. **No enviar el email de mujer a quienes solo compran productos de hombre:** cuesta el envío y no mueve nada.
3. **Siguiente experimento:** probar una regla de focalización (email de hombre para todos vs email según historial)
   contra el ganador actual, con la conversión como métrica primaria y el tamaño de muestra del análisis de potencia.

## Limitaciones

- Datos de 2008 de una sola tienda; en otros mercados o canales el efecto puede ser distinto.
- Ventana de dos semanas: no se ven efectos de largo plazo, como bajas de la lista o fatiga.
- El gasto viene truncado en US$499 en la fuente, lo que subestima los pedidos grandes.
- El margen y el costo de envío son supuestos, no datos.
- Los resultados por segmento son exploratorios y requieren confirmación.

## Reproducir

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/email_ab_test.ipynb
```

## Referencias

[1] K. Hillstrom, "The MineThatData E-Mail Analytics And Data Mining Challenge", blog MineThatData, 20 de marzo
de 2008. https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html
