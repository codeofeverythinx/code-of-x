# Let's Dance

A dance read from a clip and given to a dancer made of tiny mirrors.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `cikti/dance_music.wav`: the song, as a wav file (not included, it belongs to its owners)
- `cikti/dance_beats.json`: the beat times in seconds, `{"vuruslar": [0.5, 1.0, ...]}`
- a clip of someone dancing. The steps, in order: `dance_pose2d.py`, `dance_vitpose.py`, `dance_wholebody.py`, `dance_fit.py`, `dance_lift.py`, `dance_clean.py`
- for those steps: `torch`, `ultralytics`, `transformers`, `rtmlib` and [MotionBERT](https://github.com/Walter0807/MotionBERT) in `mocap/motionbert`
- `modeller/dansci/casual_woman_in_brown_dress_rigged_idle.glb`: [the rigged model](https://sketchfab.com/3d-models/b38456c89bf94323aa3c079f27e435ce) by florah, CC BY 4.0

## Run it

```
pip install -r requirements.txt
python uret_paralel.py dance
```

To look at single moments first (seconds):

```
python uret_paralel.py dance --kare 1 5 9
```

Everything is written to `cikti/`.
