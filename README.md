# volley3d

Van één volleybalclip naar een 3D-skelet, biomechanische metingen en een interactieve viewer.
Eén statische camera, geen markers: het net is de meetlat.

```
clip.mp4 ──► 2D-pose (YOLO11-pose) ──► kalibratie op het net ──► 3D-reconstructie ──► metingen + viewer
             bal (kleurdetectie)                                                      smash3d.json
                                                                                      index.html + footage.mp4
```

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

# 3. Viewer openen (een browser speelt de video niet af vanaf file://)
cd out && python -m http.server 8000      # open http://localhost:8000
```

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
- `index.html`: interactieve viewer (Three.js), werkt offline op de Google Fonts en de Three.js-CDN na.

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
