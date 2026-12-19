# FaceLab — čitanje s usana + analiza iskaza (detektor laži)

Radi preko web-kamere, **potpuno lokalno** (ništa se ne šalje na internet). Model lica, WASM i sav kod su u ovom folderu.

## Pokretanje
Treba ti Python 3 (python.org) i Chrome, Edge ili Firefox.

- **Windows:** dvoklik na `start-windows.bat`
- **Mac / Linux:** dvoklik na `start-mac-linux.command` (ili u terminalu `python3 start.py`)

Otvori se `http://localhost:8765` → **Pokreni kameru** → dozvoli kameru.
(Direktno otvaranje index.html ne radi: preglednik ne dozvoljava kameru i model sa file:// adrese.)

## 1. Čitanje s usana — tri izvora zajedno
| Izvor | Šta radi | Jezici |
|---|---|---|
| **Glas → tekst** | Kad pričaš naglas, prepoznaje **sve riječi** (Web Speech API preglednika) i usput **automatski uči tvoje usne** za svaku izgovorenu riječ. | bosanski, hrvatski, srpski, engleski |
| **Tvoje usne** | Lični rječnik: geometrija usana + izgled usta (DCT isječka — zubi, jezik), DTW. Čita riječi koje je naučio od tebe — i **tiho, bez glasa**. | bilo koji |
| **Engleski AI čitač usana** (eksperimentalno, isključen po defaultu) | Neuronska mreža (LRW, 500 engleskih riječi), bez treninga. Na običnoj kameri nepouzdan; licenca samo nekomercijalna. | engleski |

**Izmjerena tačnost samo sa usana** (stvarni govor, GRID korpus, govornik s1, 22 riječi izgovorene u rečenicama, 1320 testova; slučajno 4.5%):

| primjera po riječi | v2 (samo geometrija) | v3 (geometrija + izgled usta) |
|---|---|---|
| 1 | 37% | 50% |
| 3 | 49% | 65% |
| 5 | 59% | 76% |
| 8 | 67% | 81% |

Program sam skuplja do 8 primjera po riječi dok pričaš naglas, i uživo pokazuje koliko često usne pogode riječ koju je glas potvrdio. Engleski AI model na istim snimcima: 18% (top-1) za riječi iz njegovog rječnika.

- **Brzi trening:** paketi riječi (bosanske osnovne, razgovor, brojevi, engleske) — riječi se pojavljuju na videu, ti ih izgovaraš.
- **Najbolji način za bosanski:** pričaj 5–10 minuta naglas sa uključenim mikrofonom → program nauči tvoje usne za riječi koje stvarno koristiš → poslije ih čita i kad samo pomjeraš usne.
- Vizemi uživo (oblik usta za svaki glas) rade uvijek, bez treninga.
- **Telefon:** Android i iPhone dozvoljavaju mikrofon samo jednom korisniku, pa na kartici *Čitanje s usana* mikrofon služi za glas → tekst, a na kartici *Detektor laži* za analizu glasa (automatski).

## 2. Detektor laži — metoda kontrolnih pitanja (kao poligraf)
0. **Automatska baza:** nakon ~20 s mirnog sjedenja program zna tvoje normalno stanje (zadnje 3 min, medijana) — indeks stresa je uvijek u odnosu na tebe, ne na „prosječnu osobu“.
1. **Kalibracija 50 s** (`C`, preporučeno za ispitivanje): mirno i iskreno odgovaraj naglas na neutralna pitanja → lični bazni nivo (puls, glas, lice, oči, latencija).
2. Postavljaj pitanja tri tipa (lista sa `K:` / `R:` / `N:` → taster `N` prikazuje sljedeće):
   - **K kontrolno** — pitanje na koje skoro svako pomalo laže („Jesi li ikada slagao nekoga ko ti vjeruje?“)
   - **R relevantno** — ono što stvarno provjeravaš
   - **N neutralno** — „Da li sada sjediš?“
3. Svako relevantno pitanje se **poredi sa najbližim kontrolnim** po 9 kanala (puls i glas imaju dvostruku težinu, kao EDA u ESS bodovanju poligrafa):
   **≤ −4 znakovi obmane · ≥ +3 bez znakova obmane · između neodlučno.**

Kanali (12): fazna reakcija pulsa (rPPG, max 2–14 s poslije pitanja minus 4 s prije), visina glasa (F0, YIN), jačina glasa, oklijevanje (pauze u govoru), latencija odgovora (mikrofon, tačnost ~25 ms), aktivnost lica u odnosu na tvoje neutralno lice, mikroizrazi (strah/gađenje/prezir/ljutnja teže), treptanje (prag prilagođen tvojim očima), skretanje pogleda, stiskanje usana, pokreti glave, asimetrija.

## Za najbolje rezultate
- Svjetlo spreda, ravnomjerno; bez jakog svjetla iza leđa.
- Lice cijelo u kadru, kamera u visini očiju, što manje pomjeranja (puls je osjetljiv na pokrete).
- Kalibriši svaku osobu posebno, u istim uslovima kao ispitivanje.

## Iskreno upozorenje
Ne postoji tehnologija koja pouzdano otkriva laž — ni poligraf (60–90% u nezavisnim studijama, uz lažne optužbe nevinih). Program mjeri stres, uzbuđenje i kognitivno
opterećenje u odnosu na bazu; to izazivaju i nervoza, ljutnja ili neugodno pitanje. Ne koristi ga kao dokaz protiv nekoga.
Čitanje s usana prepoznaje samo riječi koje je naučilo od tebe.

## Ako nešto ne radi
Postavke → **Dijagnostika** → *Kopiraj izvještaj* (stanje kamere, mikrofona, prepoznavanja govora — bez slike i zvuka).

## Privatnost
Kamera, puls, lice i lični rječnik ostaju na uređaju. **Glas → tekst** koristi servis preglednika (Google u Chrome/Edge, Apple u Safari) — isključi ga u Postavkama ako ne želiš da zvuk izlazi s uređaja; ostalo radi i bez njega.

## Tehnologija
MediaPipe Face Landmarker 0.10.35 (478 3D tačaka, 52 blendshape signala, matrica poze) · vlastiti JS moduli:
`js/lips.js` (obilježja usana, VAD, vizemi, DTW + one-pass dekodiranje), `js/pulse.js` (rPPG), `js/truth.js` (analiza iskaza), `js/main.js` (UI).

Engleski čitač usana: Ma, Wang, Petridis, Shen, Pantic — *Training Strategies for Improved Lip-Reading* (ICASSP 2022), model `snv1x_dsmstcn3x` iz repozitorija mpc001/Lipreading_using_Temporal_Convolutional_Networks; licenca u `models/LICENSE-lipreading-model.txt` (samo nekomercijalno, lično istraživanje). ONNX Runtime Web (MIT) u `vendor/ort/`.
