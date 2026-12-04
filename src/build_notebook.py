"""Genera notebooks/email_ab_test.ipynb (luego se ejecuta con nbconvert)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Experimento A/B/n de email marketing: ¿qué campaña vale la pena enviar?

**Carlos Eduardo López Urbais · Diciembre 2026**

Datos: experimento aleatorizado de MineThatData (Kevin Hillstrom, 2008). 64.000 clientes de una tienda
minorista que compraron en los últimos 12 meses, repartidos al azar en tres grupos: email con productos de
hombre, email con productos de mujer y sin email (control). Se mide durante las dos semanas siguientes si el
cliente visitó la web, si compró y cuánto gastó.

**Preguntas de negocio**
1. ¿Alguna de las dos campañas aumenta las compras frente a no enviar nada? (métrica primaria: conversión)
2. ¿Cuál de las dos funciona mejor?
3. ¿Cuánto ingreso adicional genera por cada 1.000 emails y bajo qué supuestos es rentable?
4. ¿El efecto cambia según el tipo de cliente? (exploratorio)

**Plan de análisis definido antes de mirar los resultados**
- Revisar la aleatorización: proporción de muestras (SRM) y balance de covariables.
- Métrica primaria: conversión. Secundarias: visita y gasto por cliente.
- Tres comparaciones por métrica (Hombre vs Control, Mujer vs Control, Hombre vs Mujer) con corrección de Holm.
- Intervalos de confianza del 95 %; para el gasto, bootstrap porque la distribución es muy asimétrica.
- Potencia y efecto mínimo detectable (MDE) para saber qué podía detectar el experimento.
- Ajuste por covariables (regresión) para reducir la varianza.
- Heterogeneidad por segmento solo como análisis exploratorio.""")

code("""import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

RNG = np.random.default_rng(42)
ROOT = Path('..')
FIGS = ROOT / 'figs'
RES = ROOT / 'results'
FIGS.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})

df = pd.read_csv(ROOT / 'data' / 'hillstrom_email_experiment.csv')
df['zip_code'] = df['zip_code'].replace({'Surburban': 'Suburban'})  # error de digitación en la fuente
ARMS = {'No E-Mail': 'Control', 'Mens E-Mail': 'Email Hombre', 'Womens E-Mail': 'Email Mujer'}
df['arm'] = df['segment'].map(ARMS)
summary = {}
df.head()""")

md("## 1. Calidad de datos")
code("""qc = {
    'filas': len(df),
    'faltantes': int(df.isna().sum().sum()),
    'gasto>0 sin conversion': int(((df.spend > 0) & (df.conversion == 0)).sum()),
    'conversion sin visita': int(((df.conversion == 1) & (df.visit == 0)).sum()),
    'clientes sin compra previa de hombre ni mujer': int(((df.mens == 0) & (df.womens == 0)).sum()),
    'gasto maximo (tope de la fuente)': float(df.spend.max()),
}
summary['qc'] = qc
pd.Series(qc)""")

md("""El dataset está limpio: no hay faltantes, toda compra tiene visita y gasto, y el gasto llega truncado en
US$499 (así viene en la fuente). Lo único corregido es la etiqueta "Surburban".""")

md("## 2. ¿La aleatorización funcionó?\n\n### 2.1 Proporción de muestras (SRM)")
code("""counts = df['arm'].value_counts().reindex(['Control', 'Email Hombre', 'Email Mujer'])
srm = stats.chisquare(counts.values)
summary['srm'] = {'n': counts.to_dict(), 'chi2': float(srm.statistic), 'p': float(srm.pvalue)}
print(counts.to_string())
print(f'Chi-cuadrado = {srm.statistic:.2f}, p = {srm.pvalue:.3f}')""")

md("### 2.2 Balance de covariables")
code("""dum = pd.get_dummies(df[['zip_code', 'channel']], dtype=float)
cov = pd.concat([df[['recency', 'history', 'mens', 'womens', 'newbie']].astype(float), dum], axis=1)

def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)

rows = []
for col in cov.columns:
    c = cov.loc[df.arm == 'Control', col]
    for arm in ['Email Hombre', 'Email Mujer']:
        rows.append({'covariable': col, 'brazo': arm, 'SMD': smd(cov.loc[df.arm == arm, col], c)})
bal = pd.DataFrame(rows)

# prueba conjunta: ¿las covariables predicen el brazo? (regresión multinomial vs modelo nulo)
import statsmodels.api as sm
X = sm.add_constant(cov.drop(columns=['zip_code_Rural', 'channel_Multichannel']))
y = df['arm'].map({'Control': 0, 'Email Hombre': 1, 'Email Mujer': 2})
mn = sm.MNLogit(y, X).fit(disp=0)
summary['balance'] = {'max_abs_smd': float(bal.SMD.abs().max()), 'joint_lr_p': float(mn.llr_pvalue)}
print(f"Máximo |SMD| = {bal.SMD.abs().max():.3f}; prueba conjunta (LR) p = {mn.llr_pvalue:.3f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
for arm, mk in [('Email Hombre', 'o'), ('Email Mujer', 's')]:
    d = bal[bal.brazo == arm]
    ax.scatter(d.SMD, d.covariable, marker=mk, label=arm)
ax.axvline(0, color='grey', lw=0.8)
for v in (-0.1, 0.1):
    ax.axvline(v, color='red', ls='--', lw=0.8)
ax.set_xlabel('Diferencia de medias estandarizada vs Control')
ax.set_title('Balance de covariables (umbral |SMD| < 0,1)')
ax.legend()
fig.tight_layout(); fig.savefig(FIGS / 'fig01_balance.png'); plt.show()""")

md("""Los tres grupos tienen el tamaño esperado (no hay SRM) y ninguna covariable se aleja del control más de lo
que se esperaría por azar. Podemos atribuir las diferencias en resultados a las campañas.""")

md("## 3. Potencia: ¿qué podía detectar este experimento?")
code("""n_arm = int(counts.min())
p0 = df.loc[df.arm == 'Control', 'conversion'].mean()
alpha_holm_peor = 0.05 / 3  # el caso más estricto de Holm con 3 comparaciones
z = stats.norm.ppf
mde_abs = (z(1 - alpha_holm_peor / 2) + z(0.8)) * np.sqrt(2 * p0 * (1 - p0) / n_arm)

# tamaño por brazo que habría hecho falta para detectar efectos más pequeños
power = NormalIndPower()
def n_needed(p_base, uplift_abs, alpha=0.05):
    es = proportion_effectsize(p_base + uplift_abs, p_base)
    return power.solve_power(effect_size=es, alpha=alpha, power=0.8, ratio=1, alternative='two-sided')

grid = pd.DataFrame({'mejora_absoluta_pp': [0.1, 0.2, 0.3, 0.5, 0.7]})
grid['n_por_brazo'] = [int(np.ceil(n_needed(p0, u / 100, alpha_holm_peor))) for u in grid.mejora_absoluta_pp]
summary['power'] = {'n_arm': n_arm, 'p0': float(p0), 'mde_abs_pp': float(mde_abs * 100),
                    'mde_rel': float(mde_abs / p0), 'grid': grid.to_dict('records')}
print(f'Conversión del control: {p0:.3%}; n por brazo: {n_arm:,}')
print(f'MDE (80 % de potencia, alfa de Holm más estricto): {mde_abs:.3%} absoluto ({mde_abs/p0:.0%} relativo)')
grid""")

code("""us = np.linspace(0.05, 1.0, 60) / 100
pw = [power.power(proportion_effectsize(p0 + u, p0), nobs1=n_arm, alpha=alpha_holm_peor, ratio=1) for u in us]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(us * 100, pw)
ax.axhline(0.8, color='red', ls='--', lw=0.8)
ax.axvline(mde_abs * 100, color='grey', ls=':', lw=0.8)
ax.set_xlabel('Mejora absoluta en conversión (puntos porcentuales)')
ax.set_ylabel('Potencia'); ax.set_title(f'Curva de potencia con {n_arm:,} clientes por brazo')
fig.tight_layout(); fig.savefig(FIGS / 'fig02_power.png'); plt.show()""")

md("""Con ~21.300 clientes por brazo y una conversión base de ~0,57 %, el experimento detecta con 80 % de potencia
mejoras de unos 0,25 puntos porcentuales. Efectos más pequeños habrían quedado como "no significativos" sin que
eso significara que no existen.""")

md("## 4. Resultados por métrica")
code("""def prop_test(a, b):
    n1, n2 = len(a), len(b)
    p1, p2 = a.mean(), b.mean()
    diff = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pp = (a.sum() + b.sum()) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    p = 2 * (1 - stats.norm.cdf(abs(diff / se0)))
    return diff, diff - 1.96 * se, diff + 1.96 * se, p, p1, p2

def boot_diff(a, b, B=4000):
    a, b = a.to_numpy(), b.to_numpy()
    idx_a = RNG.integers(0, len(a), (B, len(a)))
    idx_b = RNG.integers(0, len(b), (B, len(b)))
    d = a[idx_a].mean(1) - b[idx_b].mean(1)
    return np.percentile(d, [2.5, 97.5])

COMPS = [('Email Hombre', 'Control'), ('Email Mujer', 'Control'), ('Email Hombre', 'Email Mujer')]
rows = []
for metric in ['conversion', 'visit', 'spend']:
    for t, c in COMPS:
        a, b = df.loc[df.arm == t, metric], df.loc[df.arm == c, metric]
        if metric == 'spend':
            diff = a.mean() - b.mean()
            p = stats.ttest_ind(a, b, equal_var=False).pvalue
            lo, hi = boot_diff(a, b)
            m1, m2 = a.mean(), b.mean()
        else:
            diff, lo, hi, p, m1, m2 = prop_test(a, b)
        rows.append({'metrica': metric, 'comparacion': f'{t} vs {c}', 'tratamiento': m1, 'referencia': m2,
                     'diferencia': diff, 'ic_inf': lo, 'ic_sup': hi, 'mejora_relativa': diff / m2, 'p': p})
eff = pd.DataFrame(rows)
eff['p_holm'] = eff.groupby('metrica')['p'].transform(lambda s: multipletests(s, method='holm')[1])
eff.to_csv(RES / 'effects.csv', index=False)
summary['effects'] = eff.to_dict('records')
eff.style.format({'tratamiento': '{:.4f}', 'referencia': '{:.4f}', 'diferencia': '{:.4f}', 'ic_inf': '{:.4f}',
                  'ic_sup': '{:.4f}', 'mejora_relativa': '{:.0%}', 'p': '{:.2g}', 'p_holm': '{:.2g}'})""")

code("""rates = df.groupby('arm')[['visit', 'conversion']].agg(['mean', 'size'])
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
order = ['Control', 'Email Mujer', 'Email Hombre']
for ax, metric, title, scale in [(axes[0], 'visit', 'Visitas a la web', 100),
                                (axes[1], 'conversion', 'Conversión (compra)', 100)]:
    m = df.groupby('arm')[metric].mean().reindex(order)
    n = df.groupby('arm')[metric].size().reindex(order)
    se = np.sqrt(m * (1 - m) / n)
    ax.bar(order, m * scale, yerr=1.96 * se * scale, capsize=4, color=['#999999', '#d98c5f', '#4c72b0'])
    ax.set_title(title); ax.set_ylabel('%')
sp = df.groupby('arm')['spend'].mean().reindex(order)
ci = [np.percentile([df.loc[df.arm == g, 'spend'].sample(frac=1, replace=True, random_state=i).mean()
                     for i in range(1000)], [2.5, 97.5]) for g in order]
axes[2].bar(order, sp, yerr=np.array([[s - c[0] for s, c in zip(sp, ci)], [c[1] - s for s, c in zip(sp, ci)]]),
            capsize=4, color=['#999999', '#d98c5f', '#4c72b0'])
axes[2].set_title('Gasto por cliente (US$)')
for ax in axes: ax.tick_params(axis='x', rotation=15)
fig.suptitle('Resultados por grupo, con intervalos del 95 %')
fig.tight_layout(); fig.savefig(FIGS / 'fig03_results_by_arm.png'); plt.show()""")

md("## 5. Ajuste por covariables (reducción de varianza)")
code("""F = 'C(arm, Treatment("Control")) + recency + np.log1p(history) + mens + womens + newbie + C(zip_code) + C(channel)'
adj_rows = []
for metric in ['conversion', 'spend']:
    raw = smf.ols(f'{metric} ~ C(arm, Treatment("Control"))', df).fit(cov_type='HC1')
    adj = smf.ols(f'{metric} ~ {F}', df).fit(cov_type='HC1')
    for arm in ['Email Hombre', 'Email Mujer']:
        k = f'C(arm, Treatment("Control"))[T.{arm}]'
        adj_rows.append({'metrica': metric, 'brazo': arm,
                         'efecto_sin_ajuste': raw.params[k], 'ee_sin_ajuste': raw.bse[k],
                         'efecto_ajustado': adj.params[k], 'ee_ajustado': adj.bse[k],
                         'reduccion_varianza': 1 - (adj.bse[k] / raw.bse[k]) ** 2})
adjdf = pd.DataFrame(adj_rows)
adjdf.to_csv(RES / 'adjusted_effects.csv', index=False)
summary['adjusted'] = adjdf.to_dict('records')
adjdf""")

md("""El ajuste no cambia los efectos, como se espera en un experimento bien aleatorizado. Pero aquí casi no
reduce la varianza (≈0,2 %): el historial del último año predice muy poco si alguien compra en una ventana de
dos semanas. Es la misma idea de CUPED (usar información previa al experimento para medir con más precisión),
y este resultado muestra cuándo no ayuda: el beneficio depende de qué tan correlacionada esté la covariable con
la métrica del experimento.""")

md("## 6. ¿El efecto cambia según el cliente? (exploratorio)")
code("""df['historial'] = np.select([(df.mens == 1) & (df.womens == 0), (df.mens == 0) & (df.womens == 1)],
                            ['Solo compró hombre', 'Solo compró mujer'], 'Compró ambos')
het = []
for metric in ['conversion', 'spend']:
    for h in ['Solo compró hombre', 'Solo compró mujer', 'Compró ambos']:
        d = df[df.historial == h]
        c = d.loc[d.arm == 'Control', metric]
        for arm in ['Email Hombre', 'Email Mujer']:
            a = d.loc[d.arm == arm, metric]
            het.append({'metrica': metric, 'historial': h, 'brazo': arm, 'n_brazo': len(a),
                        'efecto': a.mean() - c.mean(),
                        'ee': np.sqrt(a.var() / len(a) + c.var() / len(c))})
het = pd.DataFrame(het)
het['ic_inf'] = het.efecto - 1.96 * het.ee
het['ic_sup'] = het.efecto + 1.96 * het.ee

# prueba de interacción: ¿el efecto de cada email depende del historial?
inter = {}
for metric in ['conversion', 'spend']:
    full = smf.ols(f'{metric} ~ C(arm) * C(historial)', df).fit(cov_type='HC1')
    names = [n for n in full.params.index if ':' in n]
    R = np.zeros((len(names), len(full.params)))
    for i, n in enumerate(names):
        R[i, list(full.params.index).index(n)] = 1
    w = full.wald_test(R, scalar=True)
    inter[metric] = float(w.pvalue)
het.to_csv(RES / 'heterogeneity.csv', index=False)
summary['heterogeneity'] = {'table': het.to_dict('records'), 'interaction_p': inter}
print('p de interacción (Wald):', {k: round(v, 4) for k, v in inter.items()})
het.round(4)""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
groups = ['Solo compró hombre', 'Solo compró mujer', 'Compró ambos']
for ax, metric, title, sc in [(axes[0], 'conversion', 'Efecto en conversión (pp)', 100),
                              (axes[1], 'spend', 'Efecto en gasto por cliente (US$)', 1)]:
    for j, (arm, col) in enumerate([('Email Hombre', '#4c72b0'), ('Email Mujer', '#d98c5f')]):
        d = het[(het.metrica == metric) & (het.brazo == arm)].set_index('historial').reindex(groups)
        x = np.arange(3) + (j - 0.5) * 0.3
        ax.errorbar(x, d.efecto * sc, yerr=1.96 * d.ee * sc, fmt='o', color=col, capsize=4, label=arm)
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(groups); ax.set_title(title); ax.legend()
fig.suptitle('Efecto vs Control según lo que el cliente compró el último año (exploratorio)')
fig.tight_layout(); fig.savefig(FIGS / 'fig04_heterogeneity.png'); plt.show()""")

md("## 7. Impacto de negocio")
code("""spend_eff = eff[(eff.metrica == 'spend') & eff.comparacion.str.endswith('vs Control')].copy()
MARGENES = [0.30, 0.50]          # supuesto: margen bruto de la tienda (no viene en los datos)
COSTO_MIL = [5.0, 20.0]           # supuesto: costo de enviar 1.000 emails, en US$
biz = []
for _, r in spend_eff.iterrows():
    for m in MARGENES:
        for cmil in COSTO_MIL:
            biz.append({'campaña': r.comparacion.split(' vs')[0], 'margen': m, 'costo_por_1000': cmil,
                        'ingreso_extra_por_1000': r.diferencia * 1000,
                        'utilidad_extra_por_1000': r.diferencia * 1000 * m - cmil,
                        'utilidad_ic_inf': r.ic_inf * 1000 * m - cmil,
                        'utilidad_ic_sup': r.ic_sup * 1000 * m - cmil})
biz = pd.DataFrame(biz)
biz.to_csv(RES / 'business_scenarios.csv', index=False)
summary['business'] = biz.to_dict('records')
biz.round(1)""")

code("""(RES / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
print('Resumen guardado en results/summary.json')""")

md("""## 8. Conclusiones y recomendación

Ver el README del repositorio para la lectura de negocio completa. En corto:
- La aleatorización es válida (sin SRM y con covariables balanceadas).
- Las dos campañas aumentan visitas, compras y gasto frente a no enviar nada; la de hombre es la más fuerte
  y también supera a la de mujer en la comparación directa.
- La campaña de mujer no mueve la conversión en quienes solo compraron productos de hombre; la de hombre funciona
  en todos los segmentos (análisis exploratorio, para confirmar con un experimento de focalización).
- Recomendación: enviar la campaña de hombre a toda la base y no enviar la de mujer a clientes que solo compran
  productos de hombre.
- **Limitaciones:** datos de 2008 de una sola tienda; ventana de dos semanas; gasto truncado en US$499; el margen y
  el costo de envío son supuestos, no datos.""")

nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'notebooks/email_ab_test.ipynb')
print('ok')
