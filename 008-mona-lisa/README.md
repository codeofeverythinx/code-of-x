# Mona Lisa

She gathers out of a galaxy, we come close, she speaks.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `monalisa.jpg`: the public domain scan from Wikimedia Commons, 1800 x 2683 pixels (the face is placed by pixel, so the size matters)

## Run it

```
pip install -r requirements.txt
python monalisa_music.py
python uret_paralel.py monalisa
```

To look at single moments first (seconds):

```
python uret_paralel.py monalisa --kare 1 5 9
```

Everything is written to `cikti/`.
The voice needs Windows: it starts as the built-in Microsoft Zira voice, then code turns it into a robot.
