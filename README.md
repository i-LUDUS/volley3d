# volley3d

Van één volleybalclip naar een 3D-skelet, biomechanische metingen en een interactieve viewer.
Eén statische camera, geen markers: het net is de meetlat.

**Demo:** https://i-ludus.github.io/volley3d/ (gesimuleerde smash, geen echte speler)

```
clip.mp4 ──► 2D-pose (YOLO11-pose) ──► kalibratie op het net ──► 3D-reconstructie ──► metingen + viewer
             bal (kleurdetectie)                                                      smash3d.json
                                                                                      index.html + footage.mp4
```

## Eigen video analyseren in de browser

Op de site (https://i-ludus.github.io/volley3d/, of `viewer/index.html` via een webserver) kies je onder
**Eigen video analyseren** een clip van je eigen toestel. De verwerking draait volledig in de browser: de video
wordt niet geüpload en verlaat het toestel niet.

1. **Video kiezen.** De beeldfrequentie wordt uit de video gemeten (aanpasbaar). Met *Van/Tot* beperk je de
   verwerking tot de aanval; 3 à 5 s is genoeg.
2. **Net aanklikken.** Zes punten in volgorde: twee op de bovenrand, twee op de onderrand, de voet van de netpaal
   en (optioneel) de antenne. Een vergrootglas helpt bij het mikken, slepen stelt bij. Kies de nethoogte en de
   camera (beeldhoek). De controle op de onderrand verschijnt meteen, zoals bij de Python-pipeline.
   De laatste kalibratie wordt in de browser bewaard ("Vorige kalibratie") en kan als `calib.json` opgeslagen
   worden, hetzelfde formaat als `--calib` van de CLI.
3. **Verwerken.** YOLO11-pose draait via [ONNX Runtime Web](https://onnxruntime.ai/) (WebGPU als de browser
   het kan, anders WebAssembly), de bal via kleurdetectie, daarna dezelfde reconstructie als in Python.
   Het resultaat verschijnt in de viewer, met de originele video en de 2D-punten erover, en is te downloaden
   als `smash3d.json`.

Snelheid: met WebGPU (recente Chrome, Edge of Safari) enkele seconden tot een minuut voor een clip van 3 s;
zonder WebGPU (WebAssembly, één thread op Pages) reken op 1 à 2 s per beeld met `yolo11n-pose` op 640 px.
Een 4K-clip kost daarnaast ongeveer 0,2 s per beeld om te decoderen.

Beperkingen in de browser:
- De video moet in de browser afspelen. H.264-MP4 werkt overal; HEVC (GoPro-instelling "HEVC", vaak bij 4K 120 fps)
  niet in elke browser. Zet de GoPro dan op H.264 of converteer eerst.
- Het standaardmodel is `yolo11s-pose` op 960 px. De Python-pipeline gebruikt `yolo11m-pose` op 1280 px en is
  daardoor iets nauwkeuriger op de 2D-punten. Kies 1280 px voor dezelfde resolutie.
- Dezelfde aannames als hieronder: nethoogte zoals gekozen, beeldhoek van de cameramodus (geen fisheye),
  geen correctie voor lensvervorming, diepte richting camera onzeker tot enkele tientallen centimeters.

Code: [`viewer/volley3d.js`](viewer/volley3d.js) volgt `camera.py` en `reconstruct.py` regel voor regel.
`tests/parity.mjs` controleert dat beide op dezelfde 2D-invoer hetzelfde resultaat geven:

```bash
python -m volley3d run clip.mp4 --calib calib.json --out out/
python tests/export_parity.py out/ > /tmp/in.json
node tests/parity.mjs /tmp/in.json calib.json out/smash3d.json
```

De modellen staan in [`docs/models/`](docs/models/) en zijn zo gemaakt (Ultralytics 8.4):

```bash
yolo export model=yolo11s-pose.pt format=onnx dynamic=True simplify=True opset=17
```

Een kopie van de viewer buiten `docs/` (bv. `out/index.html`) laadt het model van de Pages-site als het niet
naast de pagina staat.

## Installatie

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

ffmpeg en ffprobe moeten op het pad staan. De YOLO-gewichten (`yolo11m-pose.pt`) worden bij de eerste run
automatisch gedownload.

## Gebruik

```bash
# 1. Frame met pixelraster om de kalibratiepunten af te lezen
python -m volley3d calib-frame clip.mp4 --out calib.jpg

# 2. Kalibratie invullen (zie hieronder), daarna de volledige pipeline
python -m volley3d run clip.mp4 --calib calib.json --out out/ --source "Training 16/12"

# 3. Viewer openen (de viewer laadt zijn data via fetch, dus niet via file://)
cd out && python -m http.server 8000      # open http://localhost:8000
```

Installeer het pakket vanuit de repo met `pip install -e .` als je het `volley3d`-commando wilt gebruiken in
plaats van `python -m volley3d`. De viewer-app wordt dan uit `viewer/` van de repo gehaald.

Opties van `run`:

| Optie | Standaard | Betekenis |
|---|---|---|
| `--step` | zo dicht mogelijk bij 60 fps | elk n-de beeld verwerken (119 fps → 2) |
| `--width` | 1920 | verwerkingsbreedte in px |
| `--model` | `yolo11m-pose.pt` | sneller: `yolo11s-pose.pt`, nauwkeuriger: `yolo11l-pose.pt` |
| `--hand` | `right` | slaghand van de aanvaller |
| `--redo` | uit | detectie opnieuw doen in plaats van uit de cache |

De pose-detectie is het trage deel: met `yolo11m-pose` ongeveer 2,5 s per beeld op een CPU met 2 kernen,
fractie daarvan op een GPU. Het resultaat wordt in `out/pose2d.npy` bewaard, dus herhaalde runs (andere
kalibratie, andere slaghand) duren enkele seconden.

## Kalibratie

Eén keer per camerapositie. Lees de pixels af op het rasterbeeld van `calib-frame` en vul in:

```json
{
  "image_size": [1920, 1080],
  "hfov_deg": 85.8,
  "net_height": 2.43,
  "net_band_height": 1.0,
  "net_top_band":    [[1390, 285], [1900, 155]],
  "net_bottom_band": [[1390, 515], [1900, 485]],
  "post_base": [1260, 825],
  "antenna": [1390, 285]
}
```

- `net_top_band`, `net_bottom_band`: twee punten op de boven- en onderrand van het net, zo ver mogelijk uit elkaar.
- `post_base`: waar de netpaal de vloer raakt. De paal moet aan het uiteinde van het net staan.
- `antenna`: waar de antenne de netrand kruist. Daarmee komt de zijlijn op de juiste plek in de viewer.
- `net_height`: 2,43 (heren) of 2,24 (dames/gemengd recreatief, afhankelijk van de competitie).
- `hfov_deg`: horizontale beeldhoek. GoPro Linear 16:9 ≈ 86°, smartphone hoofdcamera ≈ 65–70°.
  Gebruik geen fisheye-modus (GoPro "Wide" of "SuperView"): het model gaat uit van rechte lijnen.

Controle: de run meldt waar het model de onderrand van het net verwacht. Wijkt dat meer dan 8 cm af van
`net_height - net_band_height`, dan klopt een punt of de beeldhoek niet.

Voorbeeld: [`examples/calib_gx010054.json`](examples/calib_gx010054.json) (testclip, GoPro 4K Linear, 119 fps).

## Filmtips

- Camera op statief, stil, ongeveer op heuphoogte, schuin naast het net zodat paal, netrand en de
  volledige aanloop in beeld zijn.
- Liefst 60 fps of meer; 120 fps maakt afzet en landing nauwkeuriger.
- Eén aanvaller per clip, van aanloop tot een halve seconde na de landing.

## Uitvoer

- `smash3d.json`: 3D-keypoints (COCO-17) per frame in meter, de bal, de fasen en de metingen.
  Terreincoördinaten: net op x = 0, speler op x < 0, y omhoog, z langs het net (antenne op |z| = 4,5).
- `footage.mp4`: de opname met de 2D-punten erover, synchroon met de viewer.
- `index.html`: kopie van de viewer-app, die `smash3d.json` en `footage.mp4` uit dezelfde map leest.

Metingen in `metrics`:

| Sleutel | Betekenis |
|---|---|
| `jump_height` | spronghoogte uit de vluchttijd, g·t²/8 |
| `pelvis_rise` | stijging van het bekken van afzet tot hoogste punt |
| `contact_height` | hoogte van de slaghand op het contactmoment (+10 cm voor de hand) |
| `approach_speed` | horizontale snelheid in de 0,4 s voor de afzet |
| `flight_time` | afzet tot landing |
| `penultimate_knee` | kleinste kniehoek van het steunbeen in de 0,5 s voor de afzet |
| `landing_knee` | kleinste kniehoek in de 0,4 s na de landing |
| `contact_to_net` | horizontale afstand contactpunt–net |
| `broad_jump` | horizontale verplaatsing van afzet naar landing |
| `ball_speed` | balsnelheid direct na contact (ruwe schatting) |

Deze waarden zijn bedoeld als feiten voor de DMN-scoring van i-LUDUS (bijvoorbeeld
`landing_knee < 100` → "landt met gebogen knieën").

## Viewer

De viewer is één losse app: [`viewer/index.html`](viewer/index.html) (Three.js via CDN, geen build-stap).
Hij leest standaard `smash3d.json` en `footage.mp4` uit zijn eigen map. Met URL-parameters kies je een andere clip:

```
index.html?data=clips/smash-01/smash3d.json&video=clips/smash-01/footage.mp4
```

Zonder video verdwijnt de videoband. Zonder `meta.report` (bijvoorbeeld de demo) verdwijnt het meetrapport.
Via "Eigen JSON laden" kan je ook een bestand van je computer openen.

### Online zetten met GitHub Pages

De map [`docs/`](docs/) is een kant-en-klare site met de viewer en een gesimuleerde demo
(`examples/demo_spike.py`, geen echte speler). Een verwerkte clip voeg je zo toe:

```bash
python -m volley3d site out/ docs/ --name smash-01
```

Dat zet de data en video in `docs/clips/smash-01/`, ververst `docs/index.html` met de laatste viewer en houdt
een lijst bij in `docs/clips/index.json`. Activeren: repo → Settings → Pages → Deploy from a branch → `main`, map `/docs`.

Let op: een Pages-site is altijd publiek, ook als de repo privé is (Pages op een private repo vraagt bovendien
een betaald GitHub-plan). Zet er alleen clips op van spelers die daarmee akkoord gaan.

### Online zetten met Azure Static Web Apps

Dezelfde map `docs/` kan ook als Azure Static Web App draaien, naast of in plaats van Pages. Er is geen
backend en geen build-stap: Azure serveert de bestanden zoals ze in `docs/` staan.

Het verschil met Pages zit in [`docs/staticwebapp.config.json`](docs/staticwebapp.config.json). Die zet de
headers `Cross-Origin-Opener-Policy: same-origin` en `Cross-Origin-Embedder-Policy: require-corp`. Daardoor is
de pagina *cross-origin isolated* en kan ONNX Runtime Web met meerdere threads rekenen (tot 4). Dat helpt vooral
als er geen WebGPU is. In een test met yolo11n-pose op de CPU (WebAssembly) ging één beeld van ongeveer 500 ms
naar ongeveer 250 tot 375 ms. Op Pages blijft de viewer werken met één thread. Three.js, ONNX Runtime
(jsDelivr) en de lettertypes (Google Fonts) worden met `crossorigin="anonymous"` geladen, zodat ze onder die
headers blijven werken.

Eenmalig in te stellen:

1. **Resource aanmaken.** In de Azure Portal: *Create a resource* → *Static Web App*. Kies een resourcegroep,
   een naam, plan *Free* (de app is ongeveer 55 MB, de limiet is 250 MB per omgeving) en een regio in Europa
   (bijvoorbeeld *West Europe*). Kies bij *Deployment details* de bron **Other**, niet GitHub. Anders zet Azure
   een tweede workflow in de repo, naast de workflow die hier al staat.
2. **Token kopiëren.** Open de nieuwe resource → *Overview* → *Manage deployment token* en kopieer het token.
3. **Secret instellen.** In GitHub: repo → *Settings* → *Secrets and variables* → *Actions* →
   *New repository secret*, naam `AZURE_STATIC_WEB_APPS_API_TOKEN`, waarde het token.
4. **Eerste deploy.** Ga naar *Actions* → *Azure Static Web App* → *Re-run*, of merge iets naar `main` dat
   `docs/` wijzigt. De URL staat in de Azure Portal onder *Overview* (`https://<naam>.azurestaticapps.net`).

Daarna gaat het vanzelf, via [`.github/workflows/azure-static-web-app.yml`](.github/workflows/azure-static-web-app.yml):
elke push naar `main` die `docs/` raakt, gaat naar productie. Elke pull request krijgt een eigen preview-URL
(het Free-plan heeft er 3 tegelijk), en die verdwijnt weer als de PR sluit. Zolang het secret niet bestaat,
slaat de workflow de deploy over zonder te falen.

Controle na de deploy: open de site, druk F12 en typ `crossOriginIsolated` in de console. Dat moet `true` geven.

Eigen domein (bijvoorbeeld onder i-ludus.be): resource → *Custom domains* → *Add*, met een CNAME-record bij je
DNS-beheerder. Azure regelt het certificaat zelf. Ook een Static Web App is standaard publiek: dezelfde regel
over spelersbeelden geldt hier. Afschermen met een login kan later via `staticwebapp.config.json`.

## Hoe de 3D-reconstructie werkt

1. **Camera**: het verdwijnpunt van de twee netranden geeft de kanteling van de camera; de netpaal plus de
   nethoogte geven de camerahoogte en daarmee de schaal.
2. **Looplijn**: enkels die op de vloer staan worden op het vloervlak geprojecteerd. Tijdens de vlucht beweegt het
   lichaam lineair van afzet- naar landingsplek.
3. **Keypoints**: elk punt ligt op een verticaal vlak langs de looplijn, links en rechts verschoven met een halve
   lichaamsbreedte. Het 3D-punt is het snijpunt van de camerastraal met dat vlak.
4. **Fasen**: afzet en landing uit de enkelhoogte in beeld, het slagmoment uit het omkeren van de bal
   (anders: hoogste stand van de slagpols).

## Beperkingen

- Eén camera: de diepte (richting camera) is de zwakste as, reken op enkele tientallen centimeters.
  Hoogtes en tijden zijn nauwkeuriger (enkele centimeters).
- Bewegingen dwars op de looplijn (armen naar opzij, romprotatie) worden afgevlakt.
- De bal wordt in het vlak van de slaghand gelegd: de balsnelheid is een orde van grootte.
- Lensvervorming wordt niet gecorrigeerd.

Met een tweede camera kan stap 3 vervangen worden door echte triangulatie; dat is de logische volgende stap.

## Licentie

Copyright © 2026 i-LUDUS (https://i-ludus.net).

volley3d valt onder de [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only). Je mag de code gebruiken,
aanpassen en verspreiden, op voorwaarde dat afgeleid werk onder dezelfde licentie blijft en de broncode
beschikbaar is, ook als je het als online dienst aanbiedt.

De licentie volgt die van [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), dat ook onder AGPL-3.0
valt en waar deze pipeline rechtstreeks op steunt. Voor gebruik zonder de AGPL-verplichtingen is een
Enterprise-licentie van Ultralytics nodig.

De ONNX-modellen in `docs/models/` zijn exporten van de YOLO11-pose-gewichten van Ultralytics en vallen ook onder
AGPL-3.0.

Three.js (MIT) en ONNX Runtime Web (MIT) worden alleen in de browser via een CDN geladen en maken geen deel uit
van deze repo.
