# FaceLab — čitanje s usana + analiza iskaza (detektor laži)

Radi preko web-kamere, **potpuno lokalno** (ništa se ne šalje na internet). Model lica, WASM i sav kod su u ovom folderu.

## Pokretanje
Treba ti Python 3 (python.org) i Chrome, Edge ili Firefox.

- **Windows:** dvoklik na `start-windows.bat`
- **Mac / Linux:** dvoklik na `start-mac-linux.command` (ili u terminalu `python3 start.py`)

Otvori se `http://localhost:8765` → **Pokreni kameru** → dozvoli kameru.
(Direktno otvaranje index.html ne radi: preglednik ne dozvoljava kameru i model sa file:// adrese.)

## 1. Čitanje s usana
- **Vizemi uživo** (bez treninga): oblik usta svakog glasa — A, E/I, O, U/V, M/B/P, F/V, S/Z/C, Š/Ž/Č, T/D/N/L, K/G/H.
- **Prepoznavanje riječi:** upiši riječ → **Snimi** (ili `R`) → odbrojavanje → izgovori. 3–5 primjera po riječi.
  Nakon toga program sam detektuje kad pričaš i ispisuje riječi. Radi i bez glasa (nijemo izgovaranje).
- Duži iskazi se dekodiraju kao **niz riječi** (npr. „ne hvala“, „jedan dva tri“).
- **Provjeri tačnost** = unakrsna provjera nad tvojim primjerima. Izvoz/uvoz rječnika u JSON.
- Savjet: vizuelno različite riječi (da / ne / hvala / voda) se prepoznaju najbolje; P/B/M izgledaju isto na usnama.

## 2. Detektor laži (analiza stresa)
1. **Kalibracija 45 s** (`C`): osoba iskreno odgovara naglas na neutralna pitanja koja se pojave na videu → lični bazni nivo.
2. **Pitanja:** upiši pitanje i **Postavi** (`Space`) kad završiš pitanje. Ili lista pitanja → `N` prikaže sljedeće na ekranu.
   Kraj odgovora se detektuje automatski (ili `Enter`).
3. Svaki odgovor dobija indeks 0–100 i ocjenu: *U okviru baze / Povišen stres / Visok stres — provjeriti*.

Mjereni signali (svaki kao odstupanje σ od tvoje baze):
| Signal | Kako |
|---|---|
| Puls | rPPG: boja kože čela i obraza, POS algoritam + FFT |
| Treptanje | blendshape očnih kapaka, stopa u minuti |
| Skretanje pogleda | poza glave + položaj očiju |
| Pokreti glave | ugaona brzina iz 3D matrice poze |
| Stiskanje usana | mouthPress / mouthRoll kad osoba ne priča |
| Napetost i asimetrija lica | obrve, kapci, nos; razlika lijeve i desne strane |
| Mikroizrazi | kratki (40–500 ms) bljeskovi 7 emocija: sreća, iznenađenje, strah, ljutnja, gađenje, tuga, prezir |
| Latencija odgovora | vrijeme od kraja pitanja do prvog pokreta usana |

Izvještaj: vremenska linija, tabela po pitanju, preuzimanje CSV / JSON.

## Za najbolje rezultate
- Svjetlo spreda, ravnomjerno; bez jakog svjetla iza leđa.
- Lice cijelo u kadru, kamera u visini očiju, što manje pomjeranja (puls je osjetljiv na pokrete).
- Kalibriši svaku osobu posebno, u istim uslovima kao ispitivanje.

## Iskreno upozorenje
Ne postoji tehnologija koja pouzdano otkriva laž — ni poligraf. Program mjeri stres, uzbuđenje i kognitivno
opterećenje u odnosu na bazu; to izazivaju i nervoza, ljutnja ili neugodno pitanje. Ne koristi ga kao dokaz protiv nekoga.
Čitanje s usana prepoznaje samo riječi koje je naučilo od tebe.

## Tehnologija
MediaPipe Face Landmarker 0.10.35 (478 3D tačaka, 52 blendshape signala, matrica poze) · vlastiti JS moduli:
`js/lips.js` (obilježja usana, VAD, vizemi, DTW + one-pass dekodiranje), `js/pulse.js` (rPPG), `js/truth.js` (analiza iskaza), `js/main.js` (UI).
