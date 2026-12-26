# Trabzonspor

The legend of a football club, drawn from photographs.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `cikti/trabzonspor.wav`: the song, as a wav file (not included, it belongs to its owners)
- `cikti/trabzonspor_beats.json`: the beat times in seconds, `{"vuruslar": [0.5, 1.0, ...]}`
- `trabzonspor_crest.png`: the club crest (a trademark of the club)
- `trabzonspor_foto/`: the photographs, and `trabzonspor_foto/kesim/`: a mask for each player; the script names every file

## Run it

```
pip install -r requirements.txt
python trabzonspor.py
```

Everything is written to `cikti/`.
