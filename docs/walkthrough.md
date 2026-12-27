# Genomgång av koden: vad vi har byggt och varför

Det här dokumentet går igenom systemet från datakällorna till prognosen som publiceras varje morgon. Det är skrivet för dig som ska kunna förklara varje val i en intervju, så tyngdpunkten ligger på **marknadsmekanismer och metodval**, inte på Python. Hänvisningar som `models.py:141` pekar på fil och rad i `main` (filerna under `src/elprisprognos/` om inget annat anges).

Läs gärna med koden öppen bredvid. Föreslagen läsordning står sist i varje avsnitt.

---

## 0. Den stora bilden

**Frågan systemet svarar på:** vad blir SE3:s day-ahead-pris för var och en av morgondagens 24 timmar, och hur säkra är vi?

**När frågan ställs:** på dag D-1, före kl. 12:00 CET. Det är då budgivningen i den gemensamma europeiska day-ahead-auktionen (SDAC) stänger. Kl. 12:00 kör Euphemia-algoritmen, som matchar alla köp- och säljbud i Europa samtidigt och tar hänsyn till överföringskapaciteten mellan elområdena (i Norden flow-based sedan hösten 2024). Resultatet publiceras runt 12:45. Alla elområden som hamnar i samma "pris-ö" får samma pris; när en förbindelse är fullt utnyttjad skiljer sig priserna åt. Varje område får ett **marginalpris** (pay-as-clear): det dyraste budet som behövs för att täcka efterfrågan sätter priset för alla.

Det sista är nyckeln till hela projektet. Priset i SE3 bestäms av *vilket kraftslag som är marginellt* en viss timme:

| Situation | Marginell produktion | Typiskt pris |
|---|---|---|
| Blåsigt, milt, mycket vatten | vind, kärnkraft, vatten med lågt vattenvärde | nära noll, ibland negativt |
| Normal vinterdag | vattenkraft prissatt efter sitt vattenvärde | mellannivå |
| Kallt, vindstilla, export till kontinenten full | import från/koppling till DE, DK, där gas eller kol är marginell | högt |

Vattenkraften förtjänar en extra mening eftersom den är ny för många med fjärrvärmebakgrund: vatten i ett magasin kostar inget att köra *nu*, men det kan bara användas en gång. Producenten budar därför in det till sitt **vattenvärde**, alltså det förväntade framtida priset hen avstår. Därför påverkar magasinsfyllnad och förväntningar om kontinentens priser även timmar där vatten är marginellt.

**Kedjan i koden:**

```
datakällor ──► (dag × timme)-matriser ──► features justerade till vad som var känt kl. 12 D-1
                                                     │
                       ┌─────────────────────────────┼───────────────────────────┐
                       ▼                             ▼                           ▼
                 naiva riktmärken                  LEAR                      LightGBM
                       │                             └───────── medel ──────────┘
                       │                                          │
                       └──────── walk-forward-backtest ◄──────────┤
                                 (validering, test, DM-test)      ▼
                                                        kvantiler (osäkerhetsband)
                                                                  │
                                                     daglig körning i GitHub Actions
                                                                  ▼
                                                      live/forecasts.parquet + dashboard
```

---

## 1. Målvariabeln: en (dag × timme)-matris

`data.py` hämtar SE3-priser från Energinets öppna API (`data.py:26`), som återpublicerar Nord Pools resultat utan nyckel. Två saker är värda att förstå:

* **15-minutersmarknaden.** Sedan leveransdag 2025-10-01 handlas day-ahead i 15-minutersperioder (MTU). Koden syr ihop det gamla timdatasetet och det nya kvartsdatasetet vid `cutover` (`data.py:51`) och tar timmedel (`data.py:77`). Det ger en enhetlig historik tillbaka till 2016, men döljer kvartsprofilen inom timmen. Det står som begränsning i `docs/method.md`.
* **Sommartid.** En leveransdag har 23 eller 25 timmar två gånger per år. `to_daily_matrix` (`data.py:69-89`) gör alltid 24 kolumner: dubbeltimmen på hösten medelvärdesbildas, den saknade på våren interpoleras (`data.py:86`). Det är standard i litteraturen (Lago m.fl. 2021) och gör att "timme 8 på dag D" alltid betyder samma sak. Testet `test_dst_days_have_24_hours` (`tests/test_no_leakage.py:40`) skyddar detta.

Varför en matris och inte en lång tidsserie? Därför att problemet *är* 24 samtidiga prognoser som görs vid samma tidpunkt med samma information. Timme 23 på D är inte "längre fram" än timme 0, båda bestäms i samma auktion.

**Läs:** `data.py:48-100`.

---

## 2. Läckskyddet: den viktigaste delen

Varje siffra som går in i modellen för leveransdag D måste ha varit **publicerad före kl. 12 på D-1**. Bryter man mot det blir backtesten för bra och modellen värdelös i drift. Det är också det första en erfaren analytiker granskar i ett prognossystem.

Tabellen sammanfattar vad varje källa får bidra med (detaljerna står i `entsoe_data.py:9-15`):

| Data | När publiceras den? | Vad vi använder för dag D | Var i koden |
|---|---|---|---|
| SE3-pris | D-1:s pris publiceras ~12:45 på D-2 | D-1, D-2, D-3, D-7 | `models.py:93`, `models.py:146` |
| Grannområdenas priser (SE2, SE4, NO1, NO2, FI, DK1, DK2, DE) | i **samma** auktion som SE3 för D | bara D-1 | `models.py:118`, `models.py:221` |
| Väderprognos | körningar fyra gånger per dygn | körning gjord **≥ 48 h** före leveranstimmen | `weather.py:31`, `weather.py:62` |
| Lastprognos SE3 (ENTSO-E) | senast 2 h före gate closure | prognosen för D | `entsoe_data.py:135-148` |
| Faktisk kärnkraftsproduktion | ~1 h efter drifttimmen | dygnsmedel för D-2 | `entsoe_data.py:154-157` |
| Magasinsfyllnad SE, NO | veckovis, 3:e arbetsdagen efter veckan | med 17 dagars fördröjning | `entsoe_data.py:159-164` |
| Kärnkraftsavbrott (UMM) | löpande, varje ändring är en ny revision | senaste revision skapad före 11:00 D-1 | `outages.py:223-262` |
| Gaspris TTF (PR #5, ej i main) | stängningskurs på kvällen | senaste stängning **på eller före D-2** | `gas.py:78` i PR #5 |
| Vind-/solprognos från ENTSO-E | 18:00 D-1, *efter* auktionen | **används inte** | `entsoe_data.py:17-19` |

Fyra av dessa är värda en närmare titt, eftersom de visar olika sorters läckor.

**a) Grannpriser: samma auktion.** Det är lockande att använda Tysklands pris för D, det förklarar mycket av SE3:s pris. Men det sätts i samma körning av Euphemia och är alltså okänt när du lägger ditt bud. Därför `self._lagged(x, idx, (self.horizon,))` med kommentaren "newest known day only (D-h)" (`models.py:118`); för dagen-före-modellen är horizon = 1, alltså D-1. Testet `test_neighbour_prices_for_target_day_are_not_used` (`tests/test_no_leakage.py:48-57`) sätter grannpriset för D till 10⁶ och kräver att prognosen inte ändras.

**b) Väder: det vanliga arkivet läcker.** De flesta "historiska prognos"-arkiv syr ihop den *senaste* körningen för varje timme, alltså prognoser gjorda några timmar före leverans. Open-Meteos Previous Runs API ger i stället `variabel_previous_day2`, värdet från körningen två dygn före (`weather.py:1-12`). Det är konservativt: en verklig handlare har en körning från samma morgon (D-1), upp till ungefär ett och ett halvt dygn färskare. Våra resultat underskattar alltså vädrets värde något. Ett bra exempel på att välja den försiktiga sidan när man är osäker.

**c) Kärnkraftsavbrott: revisioner.** Enligt REMIT (EU 1227/2011) måste varje otillgänglighet ≥ 100 MW publiceras som ett Urgent Market Message. Varje förlängning eller ändring blir en *ny revision* av samma meddelande. ENTSO-E:s list-API ger bara senaste revisionen. Om man använder den läcker man: Oskarshamn 3:s revision 2025 aviserades som tre veckor och förlängdes 13 gånger till sju månader (`outages.py:21-29`, figuren `reports/nuclear_umm.png`). En modell som tränas på slutversionen "vet" redan i april att reaktorn står till november.

Därför laddar `download_nuclear_umm` ner hela revisionshistoriken per avbrott (`outages.py:131-186`), och `known_unavailability` väljer för varje leveransdag den senaste revision som skapats före 11:00 D-1 (`outages.py:241-246`). Annullerade meddelanden räknas som inget avbrott (`outages.py:246`), och överlappande meddelanden för samma anläggning kapas vid dess nominella effekt (`outages.py:261`). Testet `test_extension_published_after_cutoff_is_not_used` (`tests/test_outages.py:22-33`) bygger ett påhittat fall där en förlängning publiceras kl. 14 och kontrollerar att den inte syns dagen efter.

**d) Magasin: publiceringsregler.** Fyllnadsgraden stämplas med veckans start men får publiceras först tredje arbetsdagen efter veckans slut. Koden behandlar värdet som känt 17 dagar efter veckostart (`entsoe_data.py:163`), med marginal.

**Hur vet vi att det håller?** Två sätt:

1. **Strukturellt.** Backtesten skickar bara historik *till och med D-1* till modellen (`evaluate.py:19`). Modellen kan inte titta på det den ska gissa.
2. **Förgiftningstest.** `test_forecast_ignores_target_and_future` (`tests/test_no_leakage.py:26-37`) sätter alla priser från D och framåt till 10⁶ och kräver identiska prognoser. Det är ett enkelt men kraftfullt mönster: *ändra framtiden och se att inget händer*.

En känd svaghet som står i `docs/method.md`: ENTSO-E:s lastprognos lagras som den ser ut i dag. Om TSO:n reviderat en prognos efter auktionen är historiken lite bättre än vad som var känt i realtid.

**Läs:** `entsoe_data.py:1-20`, `outages.py:1-34` och `223-261`, `tests/test_no_leakage.py`, `tests/test_outages.py`.

---

## 3. Features: vad driver priset, och hur kommer det in i modellen

`pipeline.py:21-86` samlar ihop allt och bygger modelluppsättningen. Grupperat efter vad det fångar:

| Grupp | Fångar | Kod |
|---|---|---|
| Prislagg D-1, D-2, D-3, D-7 (alla 24 timmar) | nuvarande "tillstånd": bränslepriser, vattenläge, avbrott som pågår, veckomönster | `models.py:93`, `models.py:146` |
| Veckodag | lägre last på helger | `models.py:146` (`np.eye(7)`) |
| Svensk kalender | helgdagar, klämdagar, julperioden | `calendar_features.py:28-52` |
| Grannpriser D-1 | var Sverige står relativt kontinenten och Norge; Tysklands pris bär gas- och CO₂-kostnaden | `pipeline.py:18`, `entsoe_data.py:34` |
| Temperatur Stockholm/Göteborg | uppvärmningslast (Sverige har mycket eluppvärmning) | `weather.py:41` |
| Vind 100 m i SE2, SE3, DK/Nordtyskland | utbud med marginalkostnad noll, i Sverige och i de områden SE3 kopplas mot | `weather.py:42-44` |
| Lastprognos SE3 | efterfrågan, enligt Svenska kraftnät | `entsoe_data.py:135` |
| Kärnkraft SE3 och FI | basutbud ~6,9 GW i SE3 | `entsoe_data.py:154`, `pipeline.py:60-83` |
| Magasinsfyllnad SE och NO | vattenvärdet | `entsoe_data.py:159` |
| Egen vind- och solprognos (MW) för SE3, SE4, DK1, DK2 och tysk residuallast | utbud med marginalkostnad noll, och hur långt upp i den tyska meritordningen priset går | `renewables.py` |

Ett mönster värt att lägga märke till: **laggarna är "tillstånd", vädret är "nyheter".** Gårdagens pris innehåller redan det mesta som rör sig långsamt (gaspris, vattenläge, en reaktor som stått i en vecka). Det som kan ändras mellan i dag och i morgon, och som inte syns i i dag, är främst vädret. Det förklarar resultaten i avsnitt 9.

**Läs:** `pipeline.py`, `calendar_features.py`, `weather.py:14-45`.

---

## 4. Modellerna

Alla modeller har samma gränssnitt: `predict(history, target_day) -> 24 priser` (`models.py:20-24`). Det gör att backtesten, ensemblen och livekörningen kan behandla dem lika.

### 4.1 Naiva riktmärken (`models.py:30-61`)

* **D-1:** i morgon blir som i dag.
* **D-7:** samma veckodag förra veckan.
* **Medel av 7 dagar.**
* **Veckodagsregeln** (Nowotarski & Weron 2018): måndag, lördag och söndag tar D-7, övriga dagar D-1. Det här är standardreferensen i forskningen om elprisprognoser (EPF) och nämnaren i **rMAE**.

Varför bry sig? Ett MAE på 18 EUR/MWh säger ingenting ensamt. Teståret hade medelpris 81 EUR/MWh och valideringsåret 46, så absoluta fel går inte att jämföra mellan perioder. rMAE = MAE / MAE(veckodagsregeln) gör det. Den första frågan en rekryterare ställer om en prognosmodell är "slår den naivt?".

### 4.2 LEAR (`models.py:67-167`)

LEAR (Lasso Estimated AutoRegressive, Lago, De Ridder & De Schutter 2021) är det öppna standardriktmärket i EPF-litteraturen. Det är tre idéer ihop:

**1. 24 separata linjära modeller, en per leveranstimme** (`models.py:163-166`). Timme 3 och timme 18 har olika dynamik: natten styrs av vind och baslast, kvällstoppen av last och import. Men *varje* timmodell får alla 24 timmar från D-1, D-2, D-3 och D-7 som input (96 variabler, `models.py:146`), så timme 18 kan använda gårdagens kväll *och* gårdagens natt. I litteraturen kallas det "multivariat" ramverk, till skillnad från att modellera en lång timserie.

**2. Robust standardisering och asinh-transform** (`models.py:141-143`):

```
z = asinh( (pris − median) / MAD )
```

Varför detta och inte log eller inget alls?

* **Inget alls:** elpriser har tunga svansar. En enstaka timme på 800 EUR/MWh dominerar en kvadratisk förlustfunktion och drar alla koefficienter.
* **log:** fungerar inte, SE3 har negativa priser och priser nära noll.
* **asinh(x)** är ≈ x för små |x| och ≈ sign(x)·ln(2|x|) för stora. Efter standardisering hamnar "normala" priser i det linjära området och spikar komprimeras logaritmiskt, oavsett tecken. Uniejewski, Weron & Ziel (2018) jämförde många sådana transformer, och asinh hörde till de bästa.
* **Median och MAD** i stället för medel och standardavvikelse, eftersom de inte påverkas av spikarna man försöker tämja.

Prognosen görs i z-rummet och transformeras tillbaka med `sinh(...) * mad + med` (`models.py:167`). Notera att grannområdenas priser transformeras med **SE3:s** median och MAD (`models.py:117`). Fundera på varför (övning 1).

**3. Lasso med straff valt via AIC** (`models.py:165`). Med 96 prislagg + 7 veckodagar + 24 värden per väderserie + grannpriser + dagliga variabler blir det runt 300 features, och de är starkt korrelerade (timme 7 och 8 i går säger nästan samma sak). Med ~728 träningsdagar behövs regularisering:

* **Lasso** (L1) krymper koefficienter och sätter många till exakt noll. Det ger variabelselektion per timme och en tolkningsbar modell. Ridge (L2) krymper men behåller allt. Lago m.fl. rekommenderar Lasso-varianten som linjärt standardriktmärke.
* **`LassoLarsIC(criterion="aic")`** räknar hela regulariseringsvägen med LARS och väljer straffet λ som minimerar AIC *på träningsdatan*. Alternativet vore korsvalidering, men det är långsamt (modellen skattas om 24 gånger per dag i 730 dagar) och knepigt att göra rätt på tidsserier. Framför allt betyder AIC att **ingen hyperparameter justeras mot valideringen eller testet**.

Modellen skattas om från början varje dag på ett rullande fönster om 728 dagar (`pipeline.py:48`). Två år var något bättre än ett, men skillnaden var inte signifikant (`docs/results.md`).

Två praktiska detaljer: dagar med saknad exogen data tas bort ur träningen (`models.py:153-156`), men saknas något för *prognosdagen* kastas ett fel i stället för att gissa. Alla features standardiseras på träningsfönstret innan Lasso (`models.py:158-160`), annars skulle straffet bero på enheten (MW mot m/s).

### 4.3 LightGBM (`models.py:170-245`)

Gradient-boostade beslutsträd, med samma information som LEAR men organiserade annorlunda:

* **En global modell för alla timmar i långt format**: en rad per (dag, timme), med timmen som en feature (`models.py:196-223`). Träden kan då lära sig interaktioner som "vind betyder mer på natten" eller "kyla betyder mer på vardagar" utan att du specificerar dem.
* **Extra sammanfattningar av D-1**: medel, min, max och sista timmen (`models.py:213`).
* **L1-förlust** (`objective="l1"`, `models.py:243`) på samma asinh-skala. L1 skattar medianen och är robust mot spikar, och MAE är det mått vi utvärderar på.
* **Fasta hyperparametrar** (`models.py:181-183`): 400 träd, inlärningstakt 0,03. De är rimliga standardvärden och inte trimmade mot data. Det är ett medvetet val för att inte fuska med teståret, men det betyder att LightGBM troligen kan bli lite bättre.

Svagheten är att träd **inte kan extrapolera**: de förutsäger aldrig ett pris utanför vad de sett i träningen. Om teståret har högre nivå än de två föregående åren blir LightGBM för låg. LEAR, som är linjär, kan följa med.

### 4.4 Ensemble (`models.py:248-256`)

Ett rakt medelvärde av LEAR och LightGBM. Ensemblen slår båda (18,8 mot 19,7 för LEAR, DM p < 0,001), fast LightGBM ensam är sämre än LEAR. Förklaringen är att deras fel bara är delvis korrelerade: när den linjära modellen missar en icke-linjär effekt fångar träden den ofta, och när träden inte kan extrapolera drar LEAR upp. Medelvärdet av två delvis oberoende fel har lägre varians.

**Lika vikter** är ett aktivt val. Att skatta vikterna skulle kräva data, och skattade man dem på teståret vore resultatet inte längre ärligt.

**Läs:** hela `models.py`. Det är den viktigaste filen.

---

## 5. Utvärdering

### 5.1 Walk-forward-backtest (`evaluate.py:13-37`)

För varje dag i utvärderingsperioden: ge modellen historiken fram till D-1, skatta om, prognostisera D. Precis som i drift. Dagarna är oberoende av varandra och körs därför parallellt (`evaluate.py:36`).

### 5.2 Validering och test (`scripts/run_backtest.py:31-34`)

* **Validering** 2024-12-15 – 2025-12-14: här jämförs och väljs modeller.
* **Test** 2025-12-15 – 2026-12-14: ska bara användas för att rapportera.

Ärligt sagt har teståret inte hållits helt orört. Väderarkivet börjar i mars 2024, för sent för att träna inför valideringsåret, så alla vädermodeller kunde bara utvärderas på test (`scripts/run_backtest.py:52` hoppar över `_wx`-modeller på validering). Specifikationen var fixerad i förväg, men teståret har sedan använts i flera omgångar jämförelser (väder, ENTSO-E, UMM, gas). Varje gång man väljer något efter att ha sett testresultatet läcker lite information från testet in i modellvalet. README och `docs/results.md` säger detta öppet. Därför är **liveprognoserna** (avsnitt 8) den enda utvärderingen som inget val kan ha anpassats mot.

### 5.3 Mått (`evaluate.py:40-56`)

* **MAE**: det huvudsakliga måttet, i EUR/MWh.
* **RMSE**: straffar stora fel hårdare.
* **rMAE**: MAE relativt veckodagsregeln, jämförbart mellan perioder.
* **Bias**: medelfelet. Ett negativt bias betyder att modellen underskattar.
* **Inte MAPE**: med priser nära noll exploderar procentfel (`evaluate.py:43-44`).

### 5.4 Diebold–Mariano-test (`evaluate.py:59-78`)

Är 18,3 verkligen bättre än 18,8, eller är det slump? DM-testet räknar dagliga förlustskillnader d_t = MAE_A(dag t) − MAE_B(dag t) och testar om medelvärdet är noll.

* Felen aggregeras **per dag** (`evaluate.py:68-69`), eftersom de 24 timmarna i ett dygn sätts i samma auktion och deras fel är starkt korrelerade. Att behandla 8 760 timmar som oberoende observationer skulle ge falskt små p-värden.
* Kvarvarande autokorrelation mellan dagar hanteras med en Newey–West-varians med 7 dagars lagg (`evaluate.py:73-76`), eftersom fel tenderar att komma i perioder (en kall vecka, ett långt avbrott).

Det här är en av de saker som skiljer ett seriöst prognosarbete från en Kaggle-notebook: varje förbättring i `docs/` anges med p-värde.

### 5.5 Resultat i korthet (test, EUR/MWh)

| Modell | MAE | rMAE |
|---|---|---|
| Veckodagsregeln | 33,8 | 1,00 |
| D-1 | 32,3 | 0,95 |
| LEAR, bara priser | 22,9 | 0,68 |
| + kalender + grannpriser | 22,0 | 0,65 |
| + väder | 19,7 | 0,58 |
| Ensemble LEAR + LightGBM | 18,8 | 0,56 |
| + ENTSO-E och UMM | 18,3 | 0,54 |
| + egen vind/sol-prognos och tysk residuallast | **17,4** | **0,52** |

Den största enskilda förbättringen kom från att gå från naivt till LEAR (−30 %). Den näst största från väder (−11 %).

**Läs:** `evaluate.py`, `scripts/run_backtest.py`, tabellen i `docs/results.md`.

---

## 6. Osäkerhetsband (`probabilistic.py`)

En punktprognos säger "45 EUR/MWh". En handlare eller en batterioptimerare vill veta om det är 45 ± 5 eller 45 ± 40. Systemet tar fram kvantilerna 5 %, 10 %, …, 95 % för varje timme (`probabilistic.py:30`).

Alla metoder är **efterbehandling** av punktprognoserna: de lär sig hur modellens egna fel har sett ut de senaste 182 dagarna före D (`probabilistic.py:89-92`), och alla de dagarnas utfall var kända före gate closure. Tre metoder jämfördes (`probabilistic.py:43-67`):

1. **Empiriska fel** (`probabilistic.py:49-51`): prognos + empiriska kvantiler av gamla fel för samma timme. Det är en form av *split conformal prediction* med rullande kalibreringsfönster.
2. **Fel på asinh-skala** (`probabilistic.py:52-56`): samma sak, men felen mäts efter asinh-transform och transformeras tillbaka runt den nya prognosen. Effekten är att bandet blir **brett när priset är högt och smalt nära noll**. Det stämmer med verkligheten: ett fel på 30 EUR/MWh är vanligt en dyr vinterkväll och osannolikt en blåsig natt på 2 EUR/MWh. Statistikerns ord är att felen är *heteroskedastiska*.
3. **QRA**, Quantile Regression Averaging (Nowotarski & Weron 2015, `probabilistic.py:57-64`): per timme och kvantil, en linjär kvantilregression av utfallet på en eller flera punktprognoser.

Efteråt sorteras kvantilerna per rad så att de aldrig korsar varandra (`probabilistic.py:67`).

**Hur bedömer man ett band?**

* **Pinball-förlust** (`probabilistic.py:113-121`): för kvantil τ straffas ett utfall över kvantilen med τ·fel och under med (1−τ)·fel. Medel över många kvantiler approximerar CRPS. Den belönar både **kalibrering** (90 %-bandet ska täcka 90 %) och **skärpa** (smalt band).
* **Täckning** (`probabilistic.py:135-145`): andel utfall inom 50 %- och 90 %-bandet.
* **Kupiec-test** (`probabilistic.py:124-132`): är täckningen signifikant skild från nominell? Med 8 760 korrelerade timmar förkastar testet även små avvikelser, så det är bara vägledande.

**Valet** gjordes på valideringsåret innan testet kördes (`scripts/run_probabilistic.py:12-16` och `104-106`). Asinh-metoden vann. På test har QRA något lägre pinball (6,97 mot 7,08, p = 0,06), men täcker bara 85 % i stället för 90 %. För någon som tar risk på bandet, till exempel en batterioperatör som budar, är ärlig täckning viktigare, så asinh-metoden behölls. Det är ett bra exempel på att välja mått efter användaren, inte efter vilket som ger lägst siffra.

En begränsning att kunna förklara: banden gäller **en timme i taget**. De säger ingenting om hur timmarna samvarierar, alltså om dygnets spread (max − min), som ett batteri faktiskt tjänar pengar på. Det skulle kräva scenarier, till exempel en copula över timmarna.

**Läs:** `probabilistic.py`, `scripts/run_probabilistic.py`.

---

## 7. Prognoser 2–7 dagar framåt

Auktionen behöver bara morgondagen, men en handlare eller en batterioperatör planerar resten av veckan också. Därför prognostiserar systemet sedan PR #6 även 2–7 dagar framåt.

**Direkt strategi, inte iterering.** Det finns två klassiska sätt att göra flerstegsprognoser:

* **Rekursivt/itererat:** kör dagen-före-modellen, mata in dess prognos som om den vore "gårdagens pris", kör igen. Billigt, men felen ackumuleras, och modellen tränades på riktiga priser och riktiga väderprognoser 48 h fram, inte på sina egna gissningar.
* **Direkt:** en separat modell per horisont h, tränad på exakt den information som finns på utfärdandedagen D-h. Det är vad koden gör (`pipeline.py:92-141`, `build_horizon_models`).

Samma LEAR- och LightGBM-klasser används, men med parametern `horizon` (`models.py:98-102`). För h > 1 blir prislaggarna h, h+1, h+2 och 7 dagar i stället för 1, 2, 3 och 7 (`models.py:102`), och grannpriserna tas från D-h (`models.py:118`, `models.py:221`). Modellen lägger till h platshållarrader för de okända dagarna så att laggarna hamnar rätt (`models.py:130-137`).

**Läckskyddet följer med horisonten.** Allt flyttas till vad som var känt kl. 11 på D-h (`pipeline.py:96-106`):

| Data | Dagen före (h = 1) | h dagar framåt |
|---|---|---|
| Priser SE3 och grannar | till och med D-1 | till och med D-h (`evaluate.py:19`) |
| Väderprognos | körning ≥ 2 dygn före leverans | körning h+1 dygn före, högst 7 (`pipeline.py:117`, `weather.py:90-94`) |
| Lastprognos från Svk | används | **används inte**: den publiceras bara för nästa dygn (`pipeline.py:121-123`) |
| Magasin | känt på D-1 | känt på D-h (`pipeline.py:129`) |
| Kärnkraftsavbrott | revisioner före 11:00 D-1 | revisioner före 11:00 D-h (`outages.py:241`) |

Kvantilerna kalibreras också på ett fönster som slutar på D-h, eftersom senare dagars utfall inte är kända när prognosen görs (`probabilistic.py:89-92`). Två nya förgiftningstester skyddar detta: `test_multi_day_horizon_uses_only_prices_up_to_issue_day` (`tests/test_no_leakage.py:86-103`) och `test_multi_day_calibration_ends_at_issue_day` (`tests/test_probabilistic.py:44`).

**Resultat (test, EUR/MWh, `scripts/run_horizons.py`):**

| Dagar framåt | Ensemble MAE | Bästa naiva MAE | Skill |
|---|---|---|---|
| 1 | 18,3 | 32,3 | 43 % |
| 2 | 24,3 | 34,9 | 30 % |
| 3 | 26,7 | 35,7 | 25 % |
| 4 | 29,2 | 36,3 | 20 % |
| 5 | 31,9 | 36,9 | 14 % |
| 6 | 33,5 | 37,6 | 11 % |
| 7 | 33,7 | 38,0 | 11 % |

Modellen slår naivt på alla horisonter, men skill faller snabbt. Det största steget sker från dag 1 till dag 2: då är det senaste kända priset två dagar gammalt i stället för ett, och lastprognosen försvinner. Efter dag 4 tappar väderprognoserna själva träffsäkerhet. Från dag 5 är den linjära LEAR lika bra som eller bättre än ensemblen: när indata är svaga har träden mindre att lära sig. Bästa naiva prognos för h > 1 är medel av de senaste 7 kända dagarna, inte "samma dag förra veckan". Det säger något om hur stor del av prisnivån som är ett långsamt tillstånd.

**Uppdatering:** tabellen ovan är den första körningen. Sedan dess har dag 2–7 fått magasinens avvikelse från det normala och egna vind- och solprognoser. Felen är nu 22,4, 24,9, 27,4, 30,2, 32,2 och 32,4 EUR/MWh för dag 2–7. Vinsten av vind och sol är 6,9 % på dag 2 och sjunker till 1,7 % på dag 7, eftersom vindprognosen själv blir sämre. Se `scripts/run_res_horizons.py` och [experiments.md](experiments.md#wind-solar-and-german-residual-load-27-days-ahead-27--lower-error-live).

**Läs:** `pipeline.py:89-141`, ändringarna i `models.py` för `horizon`, `scripts/run_horizons.py`.

---

## 8. Driften: den dagliga prognosen

### 8.1 GitHub Actions (`.github/workflows/daily_forecast.yml`)

Jobbet gör två saker per dag:

* **Morgonprognosen, många startförsök från kvällen före.** GitHub startar schemalagda jobb timmar för sent och hoppar över de flesta. `scripts/plan_run.py` tittar därför på klockan: en körning som startar efter midnatt väntar till 07:00 UTC, då väderkörningarna är klara, och gör prognosen. Nästa körning ställer sig i kö bakom den: den avslutas direkt om en liveprognos finns, och gör annars ett nytt försök.
* **12:20 UTC, efter auktionen** (13:20 vintertid): hämtar bara de publicerade SE3-priserna och bygger om dashboarden (`daily_forecast.yml:119-121`), så att man ser utfallet samma dag.

Varje körning återställer `data/` från Actions-cachen (`daily_forecast.yml:105-110`) så att bara de senaste tre veckorna behöver hämtas, committar `live/` och publicerar dashboarden på GitHub Pages (`daily_forecast.yml:130-156`).

### 8.2 Vad prognoskörningen gör (`live.py:82-126`)

1. **Uppdaterar data** inkrementellt (`live.py:54-69`): priser, väder för ledtider 2–7 dygn, ENTSO-E och nya UMM-revisioner. Varje källa uppdateras via `_try` (`live.py:42-51`): om ett API krånglar (ENTSO-E svarar ibland 504) används cachad data i stället för att hela prognosen faller. Saknas själva SE3-priserna stoppas körningen ändå, eftersom modellerna inte kan köras utan dem (`live.py:96-98`). Att UMM-cachen uppdateras dagligen betyder att revisionshistoriken nu byggs upp *i realtid*, den mest pålitliga sortens point-in-time-data.
2. **För varje horisont h = 1…7** (`live.py:92-116`): bygger den direkta modellen för h, tar medel av LEAR och LightGBM och lägger till kvantiler med asinh-metoden, kalibrerade på *den horisontens* egna sparade prognoser för de senaste 182 dagarna (`live.py:101-110`). Lagret seedades med backtesten för varje horisont (`live.py:164-180`) så att det finns något att kalibrera på från dag ett.
3. **Märker** prognoserna `live` om körningen blev *klar* före gate closure och `backfill` annars (`live.py:118-122`). Det är sluttiden som räknas, inte starttiden, så en långsam körning som blir klar 12:05 kan inte smyga in i track recorden.
4. **Sparar** utan att skriva över historien (`live.py:129-141`): en sen körning får aldrig ersätta en prognos som redan är märkt `live`. Testet `test_backfill_never_overwrites_live_forecast` (`tests/test_live.py:23`) kontrollerar detta.

Notera att dagen-före-prognosen i drift (h = 1 från `build_horizon_models`) inte är exakt samma modell som backtestens `ens_full_umm_wx`: kärnkraften kommer bara in via UMM-signalen, inte via faktisk produktion D-2. Skillnaden är liten, men den är värd att känna till när du jämför live-MAE med backtesten.

### 8.3 Dashboarden (`scripts/build_dashboard.py`)

En enda HTML-fil med inline-SVG och utan JavaScript-bibliotek: morgondagens prognos med band, de kommande 7 dagarna, de senaste 14 dagarna mot utfall och track record (MAE mot naivt, täckning) per horisont, live bredvid backtest. `live.py:144-161` kopplar ihop sparade prognoser med utfall och med ett naivt riktmärke: veckodagsregeln för h = 1, medel av de senaste 7 kända dagarna för h > 1.

**Läs:** `live.py`, `scripts/forecast_live.py`, workflow-filen, `tests/test_live.py`.

---

## 9. Vad resultaten säger om SE3

Det här avsnittet är kanske det viktigaste för en intervju, eftersom det handlar om marknaden och inte om koden.

### Varför väder gav mest (−11 %)

Vind och temperatur är **nyheter**: de ändras från en dag till nästa, och gårdagens pris vet ingenting om morgondagens väder. En prognos på hård vind i SE2, SE3 och Danmark/Nordtyskland betyder mer produktion med marginalkostnad nära noll, både i Sverige och i de områden SE3 kopplas mot via SE4 och DK1. Kyla i Stockholm och Göteborg betyder högre uppvärmningslast. Båda flyttar var på utbudskurvan priset hamnar, och det är just i övergångarna (blåsigt → stilla) som de naiva modellerna missar mest.

### Varför kärnkraftsavbrott inte gav något mätbart

UMM-signalen i sig är bra. Den förutsäger faktisk kärnkraftsproduktion bättre än D-2-värdet just de dagar då något händer (678 mot 837 MW i fel). Men prisvinsten blev noll (validering 17,27 → 17,26, p = 0,93). Rimliga förklaringar:

* **Tillståndet finns redan i priset.** Ett avbrott som pågått sedan i går syns redan i D-1-priserna i SE3 och grannområdena. Det nya är bara själva *start- och slutdagen*.
* **Systemet är flexibelt.** 1 GW mindre i SE3 täcks oftast av vattenkraft norrifrån och av import, så priseffekten blir liten de flesta timmar. Effekten är troligen stor bara när systemet redan är ansträngt (kallt, stilla, flaskhals SE2→SE3).
* **Linjär modell, dygnsmedel.** Ett dygnsmedel som går in linjärt kan inte fånga "betyder mycket bara när det är trångt". Interaktioner (avbrott × låg vind × hög last) är inte prövade.

### Varför gaspriset inte gav något (PR #5)

Gas sätter ofta marginalpriset i Tyskland, och Tyskland är kopplat till SE3 via SE4 och DK. Men i informationsmängden finns redan Tysklands day-ahead-pris för D-1, som är satt *med* den dagens gaspris. Den senaste gasstängning vi får använda är från D-2 (`gas.py:68-85` i PR #5), alltså äldre än den information Tysklands D-1-pris redan bär. Resultat: validering något sämre (17,26 → 17,32, p = 0,15), test ensemble 18,28 → 18,22 (p = 0,40). Ingen signifikant vinst.

### Varför vind, sol och tysk residuallast gav −4,6 % (PR #10)

**Residuallast** är last minus vind och sol: den efterfrågan som värmekraft, import och lagring måste täcka. I Tyskland avgör den hur långt upp i meritordningen priset hamnar (brunkol → stenkol → gas), och SE3 är kopplat till Tyskland via SE4 och DK många timmar. Det är därför den variabeln en handlare tittar på först.

Den självklara källan, TSO:ernas vind- och solprognoser på ENTSO-E, **läcker**: de måste bara publiceras kl. 18 dagen före, och när vi kollade 10:30, 11:07 och 11:31 den 19 december fanns de inte för något av de fem områdena, medan Tysklands lastprognos fanns. Vi gör därför som en tradingdesk: en egen prognos från väderkörningar som fanns före gate closure, omräknad till MW med en modell anpassad på realiserad produktion fram till D-2 (`renewables.py`). Vind går via en generisk effektkurva per punkt, sol via instrålningen.

Resultat på teståret: ensemble 18,28 → 17,44 (p < 0,001). Varför hjälper det när vi redan hade vindhastigheter? De gamla var fyra punkter. De nya är kapacitetsviktade MW över hela flottor, inklusive havsvind och sol, kombinerade med TSO:ns lastprognos till just den storhet som den tyska meritordningen svarar på. Det stämmer med lärdomen nedan: det är *nyheter* om morgondagen, inte tillstånd.

Ett "orakel" med TSO-prognoserna (som alltså inte hade gått att använda) ger 16,88. Våra prognoser tar 60 % av den vinsten. Resten handlar mest om prognosens ålder: vår väderkörning är minst 48 timmar gammal, TSO:ns några timmar. En färskare körning är nästa naturliga steg.

### Varför en färskare väderkörning inte gick live (PR #11)

Vädret vi använder är minst 48 timmar gammalt. Den färskaste körning en handlare faktiskt har vid budstoppet är ECMWF:s körning från 00 UTC samma dag, som är klar ungefär 06:30 UTC. Med samma vädermodell gav den ett dygn färskare körningen 17,79 → 17,15 (p < 0,001), alltså en tydlig vinst. Men ECMWF ensam är sämre än den blandning av modeller vi använder i dag, så mot produktionsmodellen blev det bara 17,44 → 17,15 (p = 0,064). Regeln vi satte i förväg krävde p < 0,05, så produktionen ändras inte. Lärdomen gäller metod lika mycket som marknad: två effekter (färskare men en sämre enskild modell) kan ta ut varandra, och en kontrollgrupp som håller den ena fast är det som gör att man kan se dem var för sig.

Nästa steg testas därför framåt i tiden i stället för på teståret: två skuggmodeller (ECMWF ensam och en blandning av fem modellers färska körningar) körs varje morgon bredvid livemodellen och poängsätts mot den på dashboarden. Regeln är bestämd i förväg: minst 90 dagar och p < 0,05 innan något byts. Det är så en desk testar en ny datakälla: parallellt, i skarpt läge, utan att röra det som handlas på.

### Varför vattenbalansen inte gick live (PR #15)

**Vattenbalans** är branschens mått på hur mycket energi som finns lagrad som vatten i magasin, snö och mark, jämfört med vad som är normalt för årstiden, i TWh. Den styr vattenvärdet och därmed den nordiska prisnivån: våren 2025 låg Norge och Sverige 20 TWh över normalt och SE3 kostade 46 EUR/MWh i snitt det året; hösten 2026 låg de 10 TWh under och priset 80. Månadspriset och avvikelsen korrelerar med −0,42 sedan 2018 (`reports/hydro_balance.png`).

Modellen hade redan magasinsfyllnaden, men som rå nivå. En rå nivå blandar säsong (magasinen är alltid låga i april) med avvikelse, och bara avvikelsen säger något som kalendern inte redan säger. `hydro.py` räknar därför fyllnad minus snittet för samma vecka *tidigare år* (inte senare år, då hade framtida magasin format "normalen") plus förändringen över fyra veckor. Samma 17 dagars publiceringsmarginal som förut.

Resultat: dagen-före-ensemblen 17,39 → 17,26 (p = 0,22), alltså ingen signifikant vinst, och på valideringsåret blev LEAR något sämre (17,26 → 17,64, p = 0,04). Livemodellen ändras inte. Tre lärdomar:

* **Linjära modeller extrapolerar.** Överskottet 2025 låg långt utanför de två år LEAR tränats på, och en linjär koefficient för det rakt in i priset. LightGBM, som bara kan säga "blötare än allt jag sett", blev signifikant bättre (18,86 → 18,43, p = 0,013). Det är en konkret illustration av avsnitt 4.3 åt andra hållet: trädens oförmåga att extrapolera är ibland en fördel.
* **"Nivåfelet" är mest spikar.** Biaset krymper lite (−5,7 → −4,9), men 62 % av det kommer från de 5 % timmar där vi underskattar mest. Dessutom är en del inbyggt: modellerna träffar ungefär medianen (asinh-skala, L1), och när priset är högerskevt blir medelfelet negativt även för en perfekt medianprognos. Det som återstår sitter i Q4 2026 när systemet var ansträngt, och där hjälper ett långsamt tillstånd inte.
* **Horisonten avgör.** En vecka fram hjälper vattenbalansen mer (33,74 → 32,98, p = 0,036, utforskande): där finns inget "gårdagens pris" som redan bär vattenläget. Det bekräftar lärdomen nedan från andra hållet.

**Uppföljning (PR 18): live för dag 2–7.** Eftersom dag 7-resultatet var utforskande fick dag 2–7 ett eget test med regeln låst i förväg. I stället för fem separata test (där en av fem kan bli "signifikant" av slump) användes *ett* poolat DM-test: dagliga felskillnader medelvärdesbildade över dag 2–6, med dag 7 utanför eftersom den redan var sedd. Resultat: alla horisonter blir bättre, från 0,9 % dag 2 till 2,3 % dag 7, och det poolade testet ger p = 0,018. Var för sig når bara dag 5 under 0,05. Det är just därför poolningen bestämdes i förväg: fem små vinster åt samma håll är starkare bevis tillsammans än var och en för sig. Dag 2–7 använder nu vattenbalansen, dag 1 behåller råa nivåer. Vinsten kommer från LightGBM, precis som för dag 1.

Nästa steg mot spikarna är överföringskapacitet (hur mycket som kan importeras till SE3 en viss timme), och mot nivån terminspriserna.

### Varför överföringsavbrott inte gav något (PR #16)

SE3 är ett transitområde. Priset avgörs av hur mycket billig vattenkraft som kan komma söderut genom **snitt 2** (SE2→SE3, cirka 7 GW) och hur mycket SE3 och SE4 kan exportera till kontinenten. Är snittet norrut begränsat kopplas SE3 loss från de billiga områdena; är kablarna söderut begränsade kopplas SE3 loss från Tyskland. Båda ger pristoppar (eller uteblivna toppar) som en modell utan kapacitetsdata inte kan se.

**Flow-based.** Sedan 30 oktober 2024 använder Norden **flödesbaserad marknadskoppling**. I stället för en kapacitet per gräns (NTC) får auktionen en mängd villkor på kritiska nätelement: hur mycket varje elområdes nettoposition belastar ett element (PTDF) och hur mycket marginal elementet har kvar (RAM). Auktionen väljer sedan de nettopositioner som maximerar välfärden inom de villkoren. Följden för oss: de nordiska NTC-värdena finns inte längre på ENTSO-E, och flow-based-parametrarna (JAO publicerar dem varje morgon före budstoppet) har bara historik från go-live, mindre än halva vårt träningsfönster.

Det som finns för hela perioden är TSO:ernas **REMIT-meddelanden om nätavbrott** (A78): Svenska kraftnät anger kvarvarande kapacitet per riktning, till exempel "SE2→SE3 5 700 MW 19 april–17 september 2025", ofta veckor i förväg. `transmission.py` hämtar hela revisionshistoriken (3 156 meddelanden, cirka 18 000 revisioner) och använder för leveransdag D bara den senaste revisionen före 11:00 på D-1, precis som för kärnkraften. Fyra timserier: minskning i snitt 2, annan import till SE3, export från SE3 och SE4:s kablar till kontinenten.

Resultat på teståret: ensemble 17,39 → 17,41 (p = 0,86), och på valideringsåret ingen signifikant vinst. De 5 % dyraste timmarna förbättras under 2 % och biaset där rör sig inte. Livemodellen ändras inte. Varför:

* **Signalen är långsam.** Minskningen i snitt 2 ändras med mer än 100 MW från en dag till nästa på bara 7 % av dagarna. De flesta meddelanden är månadslånga driftsäkerhetsbegränsningar, och ett tillstånd som består finns redan i gårdagens priser i SE3 och grannområdena.
* **Dagar med begränsning är svårare, men inte på grund av begränsningen.** Felet är 19,7 de dagar snitt 2 är begränsat och 13,6 de övriga, lika stort med och utan de nya variablerna. Begränsningarna markerar ansträngda perioder snarare än förklarar felen inom dem.
* **En vecka fram blir det sämre** (33,74 → 35,00, p < 0,001, utforskande). Meddelandena finns så långt i förväg, men modellen har bara gamla priser att luta sig mot och 96 nya kolumner att skatta, och de långa begränsningarna samvarierar med prisnivån i träningsfönstret på sätt som inte håller året efter. Mer data är inte alltid bättre: varje variabel kostar skattningsosäkerhet.
* **Under flow-based är ett NTC-liknande tal en grov approximation.** Vilket element som binder en viss timme beror på hela den nordiska dispatchen.

**Uppföljning: flow-based-domänen själv.** JAO publicerar varje morgon SE3:s största möjliga import och export (min/max net position) för varje timme, i snitt −12 till +15 GW. Vi tog bara rader som ändrats före 11:00 dagen före. Resultat: ensemblen blev *sämre*, 17,39 → 17,82 (p = 0,015). En kontrollmodell visar att nästan hela försämringen beror på att LEAR bara kan träna på dagarna efter go-live i oktober 2024 (17,39 → 17,77), inte på variablerna (17,77 → 17,82, p = 0,71). Lärdomen: en kapacitetsgräns säger hur långt SE3 *kan* gå, inte var auktionen hamnar. Vår tolkning (inte testad): gränsen binder sällan, och när den gör det syns trängseln ofta redan i gårdagens priser. Det spikarna kräver är en modell för när systemet är ansträngt (lite vind, hög last, begränsad import samtidigt), inte ännu en variabel i medelvärdesmodellen.

### Varför pristopparna fick en egen modell (`spikes.py`)

Fyra försök med nya variabler hjälpte inte de dyraste timmarna. Därför bytte vi fråga: inte "vad blir priset?" utan "**blir den här timmen en pristopp?**". En pristopp är en timme som kostar mer än 95 % av timmarna de senaste 90 dagarna. Gränsen är känd före budstoppet och följer prisnivån.

**Jämförelsen är det viktiga.** Prisprognosen säger redan något om risken: lägg dess egna fel från de senaste 182 dagarna på morgondagens prognos och räkna hur ofta priset hamnar över gränsen. En toppmodell är bara värd något om den slår det. Måttet är **Brier**, medelvärdet av (sannolikhet − utfall)², där lägre är bättre. Det belönar den som anger ärliga sannolikheter.

Modellen är snittet av tre sannolikheter: prisprognosens egen, LightGBM på knapphet (last, vind, sol, tysk residuallast och hur mycket de *ändrats sedan i går*) och en liten logistisk regression. Varianten valdes på valideringsåret, och reglerna committades före testkörningen.

* **Sannolikheten klarade regeln:** Brier 0,0399 → 0,0376 (p = 0,023). Larm över 50 % stämde i 74 % av fallen och fångade 56 % av topptimmarna. Risken visas därför på dashboarden.
* **Den justerade prisprognosen klarade den inte:** 17,39 → 17,16 (p = 0,24), trots p = 0,02 på valideringsåret. Topptimmarna blir bättre men alla andra timmar lite sämre. Prisprognosen är oförändrad.

Varför kan sannolikheten vara bättre utan att prisprognosen blir det? MAE belönar *medianen*. Är risken för en topp 30 % ligger medianen fortfarande i det normala läget, och då är rätt punktprognos nästan densamma som förut. Informationen om risken finns i fördelningens svans och syns inte i en enda siffra. För en batteriägare eller en handlare är det ändå den som avgör om man ska spara energi till kl. 17.

### Vad prognosen är värd: ett batteri som handlar på den (`battery.py`)

Hittills har allt mätts i MAE. Här får ett batteri (1 MW / 2 MWh, 85 % verkningsgrad, 10 EUR/MWh i slitage) planera dygnet på prognosen före budstoppet och få betalt enligt de priser auktionen faktiskt gav. Måttstocken är samma batteri med facit i hand.

**Batteriet bryr sig om ordningen, inte nivån.** Lägger du 25 EUR/MWh på alla timmar i prognosen blir planen nästan densamma. (Bara nästan: förlusterna i batteriet köps till det pris som gäller, så nivån spelar en liten roll.) Därför säger MAE dåligt vad prognosen är värd.

* **Prognosen är värd pengar:** 84 % av det möjliga, mot 77 % för den bästa enkla planen (snittet av de senaste sju dagarna). Det är cirka 37 000 kr mer per MW och år (p < 0,001).
* **Halva felet gav bara 9 % mer pengar.** Dygnsformen är ganska stabil, och den räcker långt. Under Q4 2026 var modellen inte bättre än sjudagarssnittet alls.
* **Topprisken gav ingenting** (p = 0,95). Tanken var god: med låsta volymer är vinsten linjär i priset, så ett riskneutralt batteri behöver det *förväntade* priset, medan vår prognos ligger närmare medianen. Men timmen med högst risk är nästan alltid en som planen redan säljer i (96 % av dagarna med förhöjd risk), så planen blir identisk tre dagar av fyra.
* **Kvartspriserna är nästa stora sak.** Med facit i hand ger 15-minuterspriser 13,6 % mer än timmedel. Det är mer än hela vårt försprång mot sjudagarssnittet.

**Så fungerar optimeringen.** Varje timme har två variabler, laddning och urladdning. Energin i batteriet är summan av allt som hänt hittills och måste ligga mellan 0 och 2 MWh. Det är ett linjärt program. Undantaget är negativa priser: då skulle modellen vilja ladda och ladda ur samtidigt för att få betalt för förlusterna, vilket ett batteri inte kan. Då läggs en binär variabel till per timme.

**Läs inte kronorna som en intäktskalkyl.** Nätavgifter, skatt, balansansvar, investering och stödtjänster saknas. Det är skillnaden *mellan* prognoserna som är resultatet.

### Priset per kvart (`quarters.py`)

Sedan 1 oktober 2025 sätter auktionen ett pris per kvart. Femton månader är för lite för att träna om timmodellerna, så prognosen delas upp: **timprognos + form inom timmen**. Formen summerar till noll, så timmedlet är orört.

**Varför finns det en form?** Förbrukning och solkraft ändras steglöst genom timmen, medan många kraftverk och en stor del av handeln mellan länder går i timblock. När priset stiger på morgonen är första kvarten billig och sista dyr. På kvällen är det tvärtom.

* **Felet per kvart sjönk 2,2 %** (21,96 → 21,48, p < 0,001) på testhalvåret juni–december 2026. Det låter lite, men det mesta av felet är timnivån. Själva formfelet sjönk 23 %.
* **Batteriet tjänade 5,5 % mer** (cirka 27 000 kr per MW och år, p < 0,001). Ett batteri lever på prisskillnader, och just de blir bättre.
* **Det mesta kräver ingen maskininlärning.** Att dra en lutande linje genom varje timme, mot granntimmarna, ger 82 % av den extra vinsten. Ridge + LightGBM lägger till resten (p = 0,013).
* **Utan formen var försprånget borta.** Betald per kvart gav den platta timprognosen lika mycket som ett enkelt sjudagarssnitt per kvart (p = 0,99).

**Detaljen att lägga märke till:** modellen tränas på timprognosens steg mellan timmarna, inte på de faktiska prisernas. Annars skulle den lära sig att lita på steg som är perfekt kända, vilket de aldrig är när prognosen görs.

### Osäkerhetsband per kvart (`quarter_bands.py`)

Banden på dashboarden gällde timmar. En enskild kvart är svårare att träffa än timmedlet, eftersom även formen inom timmen kan bli fel. Fem sätt att bygga banden jämfördes med **pinball loss**, ett mått som belönar band som är både smala och träffsäkra.

* **Valet:** kvartsprognosens egna fel de senaste 182 dagarna, där timmens fyra kvartar delar på felen. Det ger fyra gånger fler observationer per band, även om kvartar i samma timme är starkt beroende av varandra.
* **Pinball loss sjönk 2,6 %** på testhalvåret jämfört med att använda timbandet för alla fyra kvartar (p < 0,001).
* **Metodvalet spelade liten roll.** Att bara flytta timbandet med kvartsformen blev lika bra (p = 0,95). Vinsten kommer från formen.
* **Banden är något för smala.** 46 % av utfallen hamnade i 50-procentsbandet och 89 % i 90-procentsbandet. Täckningen varierar mellan månader, från 82 % i september till 98 % i november för det breda bandet, eftersom ett fönster på 182 dagar reagerar långsamt när marknaden blir stökigare eller lugnare.

**Att tänka på:** banden gäller en kvart i taget. De säger inget om hur kvartarna samvarierar, så de går inte att summera till ett osäkerhetsintervall för batteriets dagsvinst. Det kräver prisscenarier.

### Snabbare osäkerhetsband (`adaptive.py`)

Banden bygger på 182 dagars fel med samma vikt. Efter en lugn period är de därför för smala när marknaden blir orolig, och efter en orolig period för breda. Snabbare varianter valdes på valideringsåret och testades sedan en gång.

* **Vinnaren på valideringsåret** kombinerar två idéer. Färska fel väger tyngre (halverad vikt var 30:e dag), och varje fel delas med hur stora felen var när det gjordes och multipliceras med hur stora de är nu. Det sista kallas *filtered historical simulation* och används även för Value at Risk.
* **Täckningen blev mycket jämnare.** För timmarna minskade 90-procentsbandets genomsnittliga avstånd per månad från 90 % från 5,6 till 2,6 procentenheter. Per kvart gick september från 82 till 90 % och november från 98 till 93 %.
* **Pinball loss sjönk bara 1,3 %** (p = 0,17). Regeln krävde p < 0,05, så banden på dashboarden är oförändrade.

**Varför kan täckningen bli bättre utan att måttet rör sig?** Pinball loss är ett medel över 19 kvantiler och styrs mest av hur fel punktprognosen är, vilket inget band kan ändra. För den som sätter positionsstorlek efter bandet är jämn täckning ändå viktig. Regeln var låst i förväg, och att byta mått efter att ha sett svaret vore att välja det svar man vill ha. Därför följs den enklaste varianten i stället upp på nya, skarpa prognoser ([regeln](live.md#follow-up-faster-uncertainty-bands)).

### Hur säker är batteriets dagsvinst? Prisscenarier (`scenarios.py`)

Ett **scenario** är en möjlig prisbana för hela dygnet. Räknar du planens vinst i 1 000 scenarier får du ett intervall för dagsvinsten. Frågan är hur kvartarna ska röra sig tillsammans. Prognosfel håller i sig: rangkorrelationen mellan fel en timme isär är 0,85, sex timmar isär 0,38.

* **Oberoende kvartar är fel.** 90-procentsintervallet innehöll då bara 51 % av dagarna. Fel som varar i timmar jämnar inte ut sig över planens få block av laddning och urladdning.
* **Att hela dygnet rör sig lika är också fel** (64 %). Då tar felen vid köp och försäljning nästan ut varandra. Batteriet lever på *skillnaden* mellan timmarna, så det är osäkerheten i skillnaden som räknas.
* **Valet: en gausskopula.** En kopula skiljer på två frågor: hur osäker varje kvart är (de publicerade banden) och hur kvartarna hänger ihop (korrelationen mellan felen de senaste 182 dagarna). Med 96 kvartar och bara 182 dagar är korrelationsmatrisen brusig, så den krymps mot en enklare matris (Ledoit-Wolf).
* **Resultat på testhalvåret:** intervallen innehöll 49 % och 86 % av dagarna, och pinball loss sjönk 9,9 % mot oberoende kvartar (p < 0,001).

**En enklare metod gör samma jobb.** Lägg de senaste 182 dagarnas skillnad mellan verklig och planerad vinst på morgondagens planerade vinst. Det gav lika bra resultat (p = 0,43). Fördelen med scenarier är att samma scenarier fungerar för vilket batteri och vilken plan som helst.

**Svagheter:** mitten av intervallet låg i snitt 11 EUR per dag för högt, och scenarierna kunde inte peka ut vilka dagar som skulle gå med förlust. Därför visas ingen förlustrisk på dashboarden.

### Elhandel eller FCR-D? Batteriet får välja (`fcr.py`)

FCR-D är reserven som fångar upp stora frekvensstörningar. Du får betalt per MW och timme för att stå redo, uppåt eller nedåt. Samma effekt kan i stället handla på day-ahead.

**Budordningen avgör vad du vet.** Dagen före leverans stänger FCR-D:s första auktion 00:30, day-ahead 12:00 och FCR-D:s andra auktion 18:00. Koden räknar om hela dygnet vid varje stängning men låser bara volymerna på den marknad som stänger. Morgonens prisprognos finns alltså inte när den första auktionen stänger.

**Vad 1 MW FCR-D kostar batteriet:** 20 minuters energi i rätt riktning och 0,2 MW ledig effekt åt andra hållet, för att kunna återställa laddningsnivån. Därför kan 1 MW sälja högst 0,83 MW upp och 0,83 MW ned samtidigt.

* **Kombinationen tjänade 805 000 kr per MW** på teståret, mot 600 000 kr för bara FCR-D och 449 000 kr för bara elhandel. Marknaderna konkurrerar mindre än man tror: batteriet behöll 70 % av elhandelsvinsten.
* **Prognosen tillförde nästan ingenting i kombinationen** (8 000 kr, p = 0,26), mot 37 000 kr i ren elhandel. Regeln var bestämd i förväg, så det räknas som ett nej.
* **FCR-D-priset är den stora okända.** Att känna det i förväg vore värt 459 000 kr, mot 95 000 kr för day-ahead-priset. En del är sällsynta pristoppar i den andra auktionen, som kan vara omöjliga att förutse.
* **Intäkten från FCR-D faller:** från 1 015 000 till 600 000 kr mellan valideringsåret och teståret.

### Vad kommer FCR-D att betala? (`fcr_forecast.py`)

Batteriet ovan antog att FCR-D betalar som i går. Två saker ändrades, och tillsammans gav de **958 000 kr per MW i stället för 805 000** på teståret (+19 %, p = 0,005).

**Prognosen uppdateras när auktionerna stänger.** 00:30 bygger den på gårdagens priser och volymer, 12:00 även på första auktionens resultat och 18:00 även på elpriset för dygnet. Modellen är en ridge-regression på logaritmen av priset.

**Från median till medel.** En modell på logaritmerade priser hamnar nära medianen, det typiska priset. Men förväntad vinst beror på medelpriset, och det ligger högre eftersom några timmar är mycket dyra. Utan justering sålde batteriet allt i första auktionen och missade topparna: felet var lägre men vinsten också. Prognosen skalas därför upp med kvoten mellan verkliga och förutsagda priser det senaste halvåret.

**Prisgräns i budet.** En megawatt som säljs i första auktionen kan inte säljas i den andra. Budet i den första ska därför kräva minst det pris du väntar dig i den andra, alltså *alternativkostnaden*. Blir priset lägre behåller du kapaciteten. Det är samma tanke som bakom vattenvärdet i vattenkraft: sälj inte i dag för mindre än vad vattnet väntas vara värt senare.

* **Tre dagar med pristoppar gav 56 % av vinstökningen.** Utan dem är ökningen 68 000 kr, fortfarande statistiskt säker.
* **På valideringsåret var modellen knappt bättre än en enkel regel** (första auktionens pris som gissning för den andra, p = 0,93). Fördelen mot den regeln syns alltså bara på teståret.
* **Två tredjedelar av gapet till perfekt kunskap finns kvar**, främst toppar som inget i indata varnar för.

### Den gemensamma lärdomen

**En variabel hjälper bara om den bär information som inte redan finns i informationsmängden.** Fundamentala drivare som rör sig långsamt (bränslepriser, vattenläge, pågående avbrott) är viktiga för *prisnivån*, men för en prognos en dag framåt finns de redan i gårdagens priser. Det som hjälper är det som ändras över natten och som går att förutse: vädret. Det är samma princip som gör att en handlare bryr sig mer om *förändringen* i vindprognosen sedan i går än om nivån.

Det omvända gäller längre horisonter. För en prognos en månad eller ett kvartal fram är gas, magasin och planerade revisioner centrala, eftersom det inte finns någon "gårdagens pris" för den perioden. Vattenbalansen visar det i liten skala: ingen mätbar vinst dag 1, men en vinst som växer från 0,9 % dag 2 till 2,3 % dag 7.

---

## 10. Övningar

Här byter vi roller: du gör, jag granskar. Det finns inga lösningar här med flit. Skriv dina svar och din kod i en egen branch och be om granskning. Övningarna blir svårare uppåt.

**Övning 1: Läs och förklara (ingen kod).**
a) I `models.py:117` transformeras grannområdenas priser med SE3:s median och MAD, inte med sina egna. Vad skulle ändras om varje område fick sin egen skalning? Vilken information skulle försvinna?
b) Vad skulle hända med backtestresultatet om `(self.horizon,)` på `models.py:118` ändrades till `(0, self.horizon)`? Hur skulle du upptäcka det om någon gjorde den ändringen av misstag, och vilket befintligt test fångar det?
c) Varför används 11:00 och inte 12:00 som brytpunkt för UMM-revisioner (`outages.py:50`)?

**Övning 2: Var missar modellen?**
Använd `reports/forecasts_test.parquet` (skapas av `scripts/run_backtest.py`, finns också i projektmappen). Räkna MAE för `ens_full_umm_wx` och `naive_weekday` per leveranstimme, per månad och per veckodag. Var är rMAE högst, alltså där modellen slår naivt minst? Formulera en hypotes om *varför*, utifrån hur marknaden fungerar, innan du tittar på priserna de timmarna. Kontrollera sedan hypotesen mot data.

**Övning 3: Vilket väder spelar roll? (ablation)**
Väder gav störst vinst, men vilken del? Skriv ner en förutsägelse först: rangordna `temp_se3`, `wind_se2`, `wind_se3` och `wind_dk_de` efter hur mycket du tror att de bidrar, och motivera med marknadsmekanismer. Ta sedan bort en i taget (`weather.py:40-45`) och kör LEAR med alla övriga inputs. Använd gärna ett kortare fönster, till exempel tre vintermånader, för att spara tid. Jämför med DM-testet. Stämde förutsägelsen? Vad säger det om var SE3:s pris sätts?

**Övning 4: Det systematiska felet.**
Ensemblen har ett bias på cirka −4,5 EUR/MWh på teståret: den gissar för lågt.
a) LEAR minimerar kvadratfel i asinh-rummet och transformerar sedan tillbaka med `sinh` (`models.py:167`). Vad skattar den återtransformerade prognosen egentligen: medelvärdet av priset, medianen eller något annat? Resonera först, verifiera sedan med en liten simulering.
b) Finns det andra förklaringar till biaset (tänk prisnivå mellan träningsfönstret och teståret, och trädmodellernas egenskaper)? Hur skulle du skilja förklaringarna åt i data?
c) Föreslå en korrigering som **bara** använder information känd före gate closure, implementera den och utvärdera den först på valideringsåret.

**Övning 5: En egen feature, från källa till test.**
Välj en ny drivare som du tror bär *ny* information enligt lärdomen i avsnitt 9. Förslag: avbrott i överföringsförbindelser (UMM för transmission, till exempel snittet SE2→SE3 eller länkar till SE4, DK och FI), förändringen i vindprognosen mellan två körningar, eller en interaktion mellan kärnkraftsavbrott och prognostiserad knapphet. Gör hela kedjan själv:
1. Ta reda på exakt när datan publiceras och skriv ner regeln, som tabellen i `entsoe_data.py:9-15`.
2. Implementera hämtning och point-in-time-justering.
3. Skriv ett förgiftningstest i stil med `tests/test_outages.py` som visar att information publicerad efter brytpunkten inte används.
4. Bestäm *innan* du kör vilket resultat som räknas som en förbättring, utvärdera på validering först och test sist, och rapportera med DM-test även om resultatet blir noll.

---

## 11. Kontrollfrågor att kunna svara på i en intervju

* Varför får grannområdenas priser för D inte användas, fast de förklarar SE3:s pris så bra?
* Vad är ett vattenvärde, och varför påverkar det priset även när vattenkraften inte är marginell?
* Varför asinh och inte log? Varför Lasso och inte vanlig regression?
* Hur vet du att din förbättring inte är slump? Varför aggregera felen per dag innan DM-testet?
* Ditt bästa resultat har ett lägre pinball-värde men sämre täckning än det du valde. Varför valde du så?
* Varför gav kärnkraftsavbrott ingenting, fast kärnkraften är så stor i SE3?
* Varför en separat modell per horisont i stället för att köra dagen-före-modellen flera gånger på sina egna prognoser?
* Din modell halverar felet men ger batteriet bara 9 % mer. Varför, och vilket mått skulle du optimera mot i stället?

---

## Referenser

* Lago, De Ridder & De Schutter (2021), *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark*, Applied Energy. (LEAR, utvärderingspraxis.)
* Uniejewski, Weron & Ziel (2018), *Variance stabilizing transformations for electricity spot price forecasting*, IEEE Trans. Power Systems. (asinh.)
* Nowotarski & Weron (2015), *Computing electricity spot price prediction intervals using quantile regression and forecast averaging*, Computational Statistics. (QRA.)
* Nowotarski & Weron (2018), *Recent advances in electricity price forecasting: A review of probabilistic forecasting*, RSER. (Veckodagsregeln, probabilistiska mått.)
* Ziel & Weron (2018), *Day-ahead electricity price forecasting with high-dimensional structures: Univariate vs. multivariate modeling frameworks*, Energy Economics. (Multivariat ramverk, DM-test.)
