# David

A block of marble is struck until Michelangelo's David is free. Then he winks.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `modeller/david/david_stw.glb`: [Scan the World: Michelangelo's David](https://sketchfab.com/3d-models/6dad9f01a8c546b2a586d8795b44bb5e) by qmliu2009, CC BY 4.0
- `modeller/david/david_bas_smk.glb`: [Head Of Michelangelo's David, Optimised](https://sketchfab.com/3d-models/d29af50360624e5e9b1855666475380d) by Thomas Flynn, CC BY 4.0

## Run it

```
pip install -r requirements.txt
python david_music.py
python uret_paralel.py david
```

To look at single moments first (seconds):

```
python uret_paralel.py david --kare 1 5 9
```

Everything is written to `cikti/`.
