# Dönence

Barış Manço's song, from the first note to the last.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `cikti/dnc_music.wav`: the song, as a wav file (not included, it belongs to its owners)
- `cikti/dnc_beats.json`: the beat times in seconds, `{"vuruslar": [0.5, 1.0, ...]}`
- `donence_notes.json`: `{"notes": [[second, pitch], ...], "hits": [second, ...]}`, read from the song
- `manco.jpg`: a portrait photo for the particle portrait

## Run it

```
pip install -r requirements.txt
python donence.py
```

Everything is written to `cikti/`.
