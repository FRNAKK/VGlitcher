# VGlitcher

Versione video di [Glitcher](../glitcher): stessi effetti glitch, applicati frame per frame a un video,
con parametri che reagiscono all'audio. L'audio può essere quello del video stesso, un file audio
esterno oppure un ingresso live (microfono, line-in, interfaccia audio).

Stato: **0.3.0**. Motore, riga di comando, interfaccia grafica con riproduzione e modalità live.

## Come funziona

1. Un **video** viene letto frame per frame tramite ffmpeg.
2. Ogni effetto della **catena** (una lista ordinata, come nel Glitcher) elabora il frame.
3. Un **binding** collega un parametro numerico di un effetto a una caratteristica dell'audio:

   ```
   valore(frame) = clamp( base + amount * (max - min) * feature(frame) , min, max )
   ```

   `feature` è un valore in [0, 1] calcolato per ogni frame:

   | sorgente | cosa misura              |
   |----------|--------------------------|
   | `rms`    | volume complessivo       |
   | `sub`    | 20–150 Hz (cassa, sub)   |
   | `low`    | 150–500 Hz (basso)       |
   | `mid`    | 500–2000 Hz (voci, rullante) |
   | `high`   | 2–8 kHz (hi-hat, sibili) |
   | `onset`  | attacchi: salti improvvisi dello spettro |

   `amount` va da -1 a 1: positivo spinge il parametro verso l'alto quando il suono cresce, negativo verso il basso.

4. Il video risultante viene codificato in H.264 (MP4) e l'audio viene aggiunto.

## Installazione

Serve Python 3.10 o superiore. ffmpeg non va installato a parte: viene fornito da `imageio-ffmpeg`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Extra opzionali:

```powershell
pip install -e ".[gui]"     # interfaccia grafica (PySide6)
pip install -e ".[live]"    # ingresso audio dal vivo (sounddevice)
```

## Interfaccia grafica

```powershell
vglitcher gui
```

La finestra ha tre parti:

- **Sinistra**: la catena di effetti. Si aggiunge un effetto dal menu, si spunta/deseleziona per
  attivarlo, si riordina con Su/Giù, si rimuove.
- **Centro**: anteprima del frame, che si aggiorna mentre si modificano i valori. Sotto l'anteprima:
  - **▶ Play** riproduce il video con il suo audio (o con l'audio esterno scelto). L'anteprima segue
    l'audio inviato alla scheda, quindi immagine e suono restano sincronizzati. Il tempo di ogni frame
    è mostrato nella barra di stato: se è alto, l'anteprima salta frame.
  - **● Live input** prende l'audio da un ingresso (microfono, line-in) scegliendolo nel menu accanto;
    il video scorre in loop e gli effetti seguono il suono in tempo reale.
- **Destra**: i parametri dell'effetto selezionato. Ogni parametro numerico ha, accanto al valore,
  il menu **Audio** (rms, sub, low, mid, high, onset) e la quantità (da -1 a 1). Con "No audio" il
  parametro resta fisso.

Dalla barra in alto: apri un video, scegli un file audio esterno (oppure torna all'audio del video),
carica o salva un preset, esegui il render (Ctrl+R) con la risoluzione scelta.

## Uso da riga di comando

Elenco degli effetti e dei loro parametri:

```powershell
vglitcher effects -v
```

Render con RGB shift sui bassi e pixel sort sugli acuti, a metà risoluzione per una prova rapida:

```powershell
vglitcher render clip.mp4 -o out.mp4 --scale 0.5 `
  -e "rgb_shift" -b "0:r_dx:sub:1.0" -b "0:b_dx:high:-1.0" `
  -e "pixel_sort:threshold=60" `
  --save-preset mio_preset.json
```

- `-e NOME[:param=valore,...]` aggiunge un effetto; si può ripetere.
- `-b PASSO:PARAM:SORGENTE:AMOUNT` collega un parametro all'audio. `PASSO` è l'indice dell'effetto nella catena, partendo da 0.
- `--audio FILE` usa un altro file audio per pilotare gli effetti e lo inserisce nel risultato.
- `--no-audio` elimina la traccia audio dal risultato.
- `--preset FILE.json` carica una catena salvata; `-e` e `-b` si aggiungono dopo i passi del preset.

Analisi dell'audio, senza render (utile per capire quanto "sale" una banda):

```powershell
vglitcher analyze clip.mp4 --csv valori.csv
vglitcher analyze brano.wav --fps 30
```

Informazioni su un video:

```powershell
vglitcher probe clip.mp4
```

Audio dal vivo:

```powershell
vglitcher devices                      # elenca gli ingressi con il loro numero
vglitcher listen --device 1 --seconds 10
```

## Preset

Un preset è un file JSON con passi, valori e binding:

```json
{
  "format": "vglitcher-preset",
  "version": 1,
  "steps": [
    {"effect": "rgb_shift", "enabled": true, "values": {"r_dx": 8, "b_dx": -8}}
  ],
  "bindings": [
    {"step": 0, "param": "r_dx", "source": "sub", "amount": 1.0}
  ]
}
```

## Struttura

```
vglitcher/
  base.py, registry.py, pipeline.py, mask.py, blend.py   motore degli effetti (senza Qt)
  effects/                                               47 effetti portati da Glitcher
  video.py     lettura e scrittura video tramite pipe ffmpeg
  audio.py     analisi audio offline e in tempo reale (LiveAnalyzer)
  chain.py     catene, binding, parsing dei parametri da riga di comando
  render.py    ciclo di render: frame -> effetti -> frame
  project.py   progetto: video, audio, catena e binding (senza Qt)
  gui/         interfaccia PySide6: finestra, pannello parametri, worker in background
  preset.py    salvataggio e caricamento dei preset JSON
  live.py      ingresso audio dal vivo (sounddevice, import pigro)
  cli.py       comandi `vglitcher ...`
tests/         test del motore, dell'audio e dei round trip ffmpeg
```

Gli effetti sono le funzioni numpy di Glitcher, copiate senza modifiche al comportamento. Operano
su un'immagine alla volta, quindi nel video ogni frame è indipendente dagli altri.

## Test

```powershell
pip install -e ".[dev]"
python -m pytest -q
```

## Roadmap

- Curve di risposta per i binding (lineare, esponenziale, soglia).
- Effetti temporali (datamosh, echi tra frame) che tengono conto del frame precedente.
- Gate per i binding (soglia sotto cui il suono non conta).
- Maschere e blend per passo: il motore le applica già, ma la CLI non le espone ancora.

## Note

- Gli effetti sono copiati dal progetto Glitcher. Prima di una distribuzione pubblica vanno verificate la licenza e l'eventuale origine di ciascun algoritmo (il `HANDOFF.md` di Glitcher ne parla come decisione aperta).
- Il render passa ogni frame per numpy: a piena risoluzione alcuni effetti (per esempio pixel sort) possono essere lenti. Usare `--scale 0.5` per le prove.
