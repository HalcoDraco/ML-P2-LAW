# Maze-Hard · Què passa si l’entrenament admet més d’un camí correcte?

Roger Baiges Trilla, Pablo González Monfort i Jacobo Romero Díaz · Supervisió d’Andrea Miele · 13 de desembre de 2026

## Resum

Als 5.000 laberints nous, **Nearest i Semantic superen la recepta de referència amb 4, 16 i 128 passades**. Amb 128 passades, redueixen els errors de 556 a 481 i 483, respectivament. Això representa un 13,5% i un 13,1% menys d’errors. Les dades no permeten triar un guanyador entre les dues variants. [1](results/maze_test_5000.csv) · [2](results/maze_test_contrasts_5000.csv)

El resultat més útil per al projecte d’aturada és que **amb 16 passades les dues variants ja superen la referència amb 128**. Aquesta comparació és exploratòria. Mesura el nombre de passades del model, sense assumir que el temps d’execució baixi en la mateixa proporció. [2](results/maze_test_contrasts_5000.csv)

## Què canvia durant l’entrenament?

Tots els laberints del test admeten més d’un camí mínim, però el dataset només en marca un. Si el model troba una altra ruta igualment curta, entrenar-lo per copiar la ruta marcada el penalitza. Les tres variants parteixen del mateix LAW i mantenen el 75% de les actualitzacions d’entrenament habituals. En el 25% restant, el model genera una trajectòria pròpia i canvia l’objectiu de l’última passada. [3](results/maze_test_per_problem_5000.csv) · [4](README.md#maze)

| Variant | Quina resposta es recompensa en aquest 25%? |
|---|---|
| Referència del Jacobo | El camí que consta al dataset. |
| Nearest | El camí mínim que requereix canviar menys caselles de la predicció actual. |
| Semantic | El conjunt de tots els camins mínims, sumant la probabilitat que el model assigna a les solucions vàlides. |

En inferència, els quatre models fan servir el mateix procediment, sense cap algorisme extern que resolgui el laberint. Tots reben un encert si dibuixen qualsevol camí mínim i conserven intacta la resta del mapa. [4](README.md#maze) · [5](RUN_NOTES.md#independent-test-results)

## Percentatge de laberints resolts

Cada cel·la mostra el percentatge d’encerts i el seu interval de confiança del 95% sobre els mateixos 5.000 problemes. LAW original és el model abans del fine-tuning. [1](results/maze_test_5000.csv) · [3](results/maze_test_per_problem_5000.csv)

| Model | 4 passades | 16 passades | 128 passades |
|---|---:|---:|---:|
| LAW original | 85,66% [84,68–86,62] | 87,92% [87,00–88,82] | 88,32% [87,42–89,20] |
| Referència del Jacobo | 86,96% [86,02–87,88] | 88,70% [87,82–89,58] | 88,88% [88,00–89,74] |
| Nearest | 88,68% [87,80–89,56] | 90,04% [89,20–90,86] | 90,38% [89,56–91,18] |
| Semantic | 89,10% [88,22–89,96] | 90,22% [89,38–91,04] | 90,34% [89,52–91,16] |

## Quina diferència es manté quan comparem els mateixos laberints?

Amb 128 passades, Nearest resol 217 casos que la referència falla i en perd 142 que la referència resol. El saldo és de **75 encerts més**. Semantic en guanya 211 i en perd 138, amb un saldo de **73**. Comparar cas per cas permet estimar la incertesa del guany encara que els intervals individuals se solapin. [1](results/maze_test_5000.csv)

![Els sis intervals de Nearest i Semantic respecte a la referència queden per sobre de zero. Els tres intervals entre variants inclouen el zero.](results/maze_intervals.png)

Cada punt indica la diferència entre els dos models i cada barra mostra l’interval aparellat del 95%. El zero representa igual percentatge d’encerts. [1](results/maze_test_5000.csv) · [2](results/maze_test_contrasts_5000.csv)

**D’on surten els encerts addicionals?** Dels 75 encerts nets que guanya Nearest, 52 corresponen a l’augment de coincidències exactes amb el dataset i 23 a altres rutes vàlides. Per a Semantic, el desglossament és de 42 i 31. La hipòtesi és que evitar penalitzacions per rutes equivalents ajuda el model a aprendre millor a construir un camí mínim. El desglossament és compatible amb aquesta explicació, però per si sol no identifica el mecanisme. [1](results/maze_test_5000.csv)

## Què aporta continuar després de 16 passades?

Semantic resol 4.511 casos amb 16 passades, davant dels 4.444 de la referència amb 128. La diferència és de **+1,34 punts percentuals** [0,62–2,06]. Nearest en resol 4.502 amb 16 passades, **+1,16 punts** [0,40–1,90] respecte a la mateixa referència. [2](results/maze_test_contrasts_5000.csv)

Augmentar el pressupost de 16 a 128 dona a Semantic 6 encerts nets més (+0,12 punts [−0,06–0,30]) i a Nearest 17 (+0,34 [0,18–0,52]). Són execucions separades amb calendaris temporals diferents. Per saber què passaria si aturéssim una trajectòria de 128 al pas 16, caldria llegir la predicció en aquell pas de la mateixa trajectòria. [6](results/maze_test_budgets_5000.csv)

## Abast i incertesa

- **Selecció.** Es va triar el checkpoint de cada variant amb més encerts a 16 passades en 1.000 laberints de validació. Les tres van seleccionar l’actualització 60.276. El límit va passar de 800 a 128 abans de consultar els resultats del test. El test es va generar amb la llavor 43313, sense duplicats ni solapaments amb entrenament o validació. [5](RUN_NOTES.md#final-checkpoints-and-budget-amendment)
- **Intervals.** Per a cada proporció d’encerts, els percentils 2,5 i 97,5 del bootstrap s’han calculat directament amb la distribució binomial de 5.000 extraccions i probabilitat igual a la proporció observada. Les diferències utilitzen 20.000 rèpliques de bootstrap aparellat per laberint amb llavor 433. Els intervals són individuals. [3](results/maze_test_per_problem_5000.csv)
- **Comprovació addicional.** Les sis comparacions a igual pressupost contra la referència mantenen un valor *p* ajustat inferior a 0,001 amb la prova exacta bilateral de McNemar i la correcció de Holm. Aquesta comprovació cobreix aquestes sis comparacions. [1](results/maze_test_5000.csv)
- **Límit principal.** S’ha emprat una sola llavor d’entrenament i d’inferència. Els intervals quantifiquen la variació entre laberints amb aquests pesos fixos. La prova següent per confirmar que l’avantatge es manté en tornar a entrenar és repetir les tres receptes amb diverses llavors compartides.
