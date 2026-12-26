# They Don't Care About Us

Michael Jackson's song told with objects and crowds of real motion.

## What you need to add

These files are not in the repository, so the video does not run without them:

- `cikti/they_dont_care_music.wav`: the song, as a wav file (not included, it belongs to its owners)
- `cikti/they_dont_care_beats.json`: the beat times in seconds, `{"vuruslar": [0.5, 1.0, ...]}`
- `mj.jpg`: a portrait photo (its outline is traced by hand in the script)
- `mocap/cmu/`: `.asf` and `.amc` recordings from the free [CMU motion capture database](http://mocap.cs.cmu.edu); the script names the ones it uses
- `modeller/postal/source/sample.glb`: [military combat boot](https://sketchfab.com/3d-models/fb5e38ab2dc840ebbc03ad01d95a17c2) by denj666, CC BY 4.0
- `modeller/el/hand_gesture_1.glb`: [Hand_gesture_1](https://sketchfab.com/3d-models/97874dad2e67473e8299b5230766afd8) by flioink, CC BY 4.0
- `modeller/revolver/colt-type_revolver.glb`: [Colt-type revolver](https://sketchfab.com/3d-models/d0c9d2c989134fefb623c62b25a51daf) by Virtual Museums of Małopolska, CC0
- `modeller/terazi/vintage_-__scales_of_justice.glb`: [Vintage - Scales of Justice](https://sketchfab.com/3d-models/087a74906aa24b44b7b1cd0def74ec9f) by gozdemrl, CC BY 4.0
- `modeller/tokmak/judges_gavel.glb`: [Judge's Gavel](https://sketchfab.com/3d-models/8d95b6f773474828ac1ee80de45b2e3d) by rynnytry, CC BY 4.0
- `modeller/spiker/dennis_posed_004_-_male_standing_business_model.glb`: [Dennis Posed 004](https://sketchfab.com/3d-models/e211ffd52a96416e89c0cc415a388d61) by Renderpeople, CC BY 4.0
- `modeller/tv_02/television_02_1k.gltf`: [Television 02](https://polyhaven.com/a/television_02) from Poly Haven, CC0

## Run it

```
pip install -r requirements.txt
python uret_paralel.py they_dont_care
```

To look at single moments first (seconds):

```
python uret_paralel.py they_dont_care --kare 1 5 9
```

Everything is written to `cikti/`.
