# Code of X

The code behind the videos of [@codeofeverything](https://www.instagram.com/codeofeverything/).
Every video is drawn by code, particle by particle: no AI images, no footage.

Take what you like. Each folder is one video and stands on its own: download it and run it.

| No | Video | What it is | Runs as it is |
|---|---|---|---|
| [001](001-donence) | [Dönence](001-donence) | Barış Manço's song, from the first note to the last. | no |
| [002](002-numb) | [Numb](002-numb) | The chorus of Linkin Park's song as wooden figures on strings. | no |
| [003](003-skyscraper) | [Skyscraper](003-skyscraper) | An 88-floor tower, a countdown, and the fall. | yes |
| [004](004-birth) | [Birth](004-birth) | From a single cell to a newborn, then out through the eye to a galaxy. | yes |
| [005](005-they-dont-care-about-us) | [They Don't Care About Us](005-they-dont-care-about-us) | Michael Jackson's song told with objects and crowds of real motion. | no |
| [006](006-trabzonspor) | [Trabzonspor](006-trabzonspor) | The legend of a football club, drawn from photographs. | no |
| [007](007-david) | [David](007-david) | A block of marble is struck until Michelangelo's David is free. Then he winks. | no |
| [008](008-mona-lisa) | [Mona Lisa](008-mona-lisa) | She gathers out of a galaxy, we come close, she speaks. | no |
| [009](009-lets-dance) | [Let's Dance](009-lets-dance) | A dance read from a clip and given to a dancer made of tiny mirrors. | no |
| [010](010-v8) | [V8](010-v8) | A V8 engine: every part follows from one number, the angle of the crankshaft. | yes |
| [011](011-doomsday) | [Doomsday](011-doomsday) | Two Earths meet. | yes |
| [012](012-domino) | [Domino](012-domino) | 29 dominoes, each 1.5 times taller than the last: from 5 mm to a 426 m tower. | yes |
| [013](013-new-year) | [New Year](013-new-year) | Earth closes its lap; in the last five seconds we fall from space into a city square at midnight. | yes |

"No" means the video also needs files that are not ours to share (a song, a photo, a 3D scan).
The folder's README says which ones.

## What you need

- Python 3.12 and [ffmpeg](https://ffmpeg.org) on the PATH
- Windows, or your own fonts: the text uses Consolas and Bahnschrift, set in `kaos_film.py`,
  `schrodinger_film.py`, `parcacik_film.py`, `parcacik_film4.py` and `kapak.py`
- Patience: a full video is 1080 x 1920 at 60 frames a second. `uret_paralel.py` renders in parallel;
  its second argument is the number of processes, 8 by default

## How it works

- `<video>.py` holds the shapes. A shape is a function that gives every particle its place, brightness
  and the direction it faces at time `t`.
- `<video>_music.py` synthesises the sound and writes the beat times the picture follows.
- `parcacik_film4.py` is the engine: camera, light, transitions and the video file.
- `kapak.py` draws the cover.

The engine is written in Turkish, the videos in English. Some words you will meet: `parcacik` particle,
`cikti` output, `kare` frame, `vurus` beat, `isik` light, `kapak` cover, `uret` render.

## License

[MIT](LICENSE) for the code. Songs, photos, crests and 3D models belong to their owners and are not included.
