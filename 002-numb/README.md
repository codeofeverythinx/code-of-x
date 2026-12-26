# Numb

The chorus of Linkin Park's song as wooden figures on strings.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `cikti/numb_music.wav`: the song, as a wav file (not included, it belongs to its owners)
- `cikti/numb_beats.json`: the beat times in seconds, `{"vuruslar": [0.5, 1.0, ...]}`

## Run it

```
pip install -r requirements.txt
python uret_paralel.py numb
```

To look at single moments first (seconds):

```
python uret_paralel.py numb --kare 1 5 9
```

Everything is written to `cikti/`.
