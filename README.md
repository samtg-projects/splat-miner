![A house on a river, rebuilt in 3D from old holiday photos](docs/images/hero.jpg)

# Splat miner

Point it at years of holiday photos and video. It finds the moments where someone happened to walk around a place with a camera, and turns them into 3D scenes you can move through (Gaussian splats).

Nobody took these photos for 3D. That's the fun of it.

![Moving through the river house](docs/images/river.gif)

| | |
|---|---|
| ![](docs/images/kitchen.jpg) | ![](docs/images/chairs.jpg) |
| ![](docs/images/temple.jpg) | ![](docs/images/headland.jpg) |

The beach chairs came from 4 photos, and the headland from 7.

## Run it

You need Python 3.10 or later, `ffmpeg`, `g++`, [COLMAP](https://colmap.github.io/) and [Brush](https://github.com/ArthurBrussee/brush). Training needs a GPU that Brush can use.

```bash
pip install -e .
export BRUSH=/path/to/brush_app      # if it isn't on your PATH
export COLMAP_GPU=1                  # if your COLMAP is built with CUDA

splat-miner scan ~/Pictures          # find the places and rank them
splat-miner cook                     # build them, best first (-n 5 stops after five)
```

Then open `splat-work/index.html`: the results, sharpest first.

Stop it whenever you like: it carries on where it left off. Your photos are only read. Everything it makes goes in `splat-work/`. The first scan downloads the CLIP model. Your photos never leave your machine.

The `.ply` files open in Brush, or in a browser at [SuperSplat](https://superspl.at/editor).

## How it chooses

1. **Split.** Photos from one folder become a run, and a 15-minute gap starts a new one. Each video is its own run, at one frame a second. Copies count once.
2. **Rank.** CLIP measures how alike each picture is to the next, a cheap stand-in for overlap. Runs that look like boats, cars, pools, crowds or night go to the back of the queue. Nothing is thrown away.
3. **Try it quickly.** COLMAP works out where each photo was taken from, then Brush trains for 3,000 steps.
4. **Look at it.** A small CPU renderer stands inside the scene, turns to the most detailed view and takes a picture. The score is how sharp that picture is.
5. **Train the good ones longer.** Anything over the bar gets 10,000 steps. The gallery shows whichever version came out sharper.

**Why score a picture?** We graded 68 quick results by eye, without seeing any numbers, then checked which number agreed (1.0 is perfect, 0.5 is a coin toss):

| score | picks out the good ones |
|---|---|
| **sharpness of the picture** | **0.93** |
| PSNR on held-out photos | 0.54 |
| share of photos COLMAP placed | 0.49 |

It's a small test: one grader (an AI agent), one view of each scene, and the same picture for the grade and the score.

## What to expect

Most photos don't make a scene. We tried 224 runs: 171 made some kind of splat, 27 cleared the bar on the quick pass, and 12 have been picked as keepers so far. The rest look like this:

![Six runs that didn't work](docs/images/failures.jpg)

- **Works:** short walks around something that stays still, with plenty of overlap.
- **Fails:** boats, car windows, tripods, crowds, and anything where the camera turned but didn't move.
- **People turn into smears** if they moved.
- **Sharp only near where the photos were taken.** Step too far and it breaks into streaks.

## What's been tested

The pictures here came from the original version, which runs as a service on our own machines. This repo is the same method rewritten to stand alone.

- The tests use stand-ins for COLMAP and Brush. Run them with `pip install -e ".[dev]" && pytest`.
- The whole pipeline has also run on Linux with COLMAP 3.13, Brush 0.3.0 and a public set of 11 photos. That machine had no usable GPU, so the training was only a few dozen steps.
- It hasn't been run on macOS or Windows.
- It doesn't handle 360 video or RAW files. The original has an early version of 360.

## Built on

COLMAP finds the cameras, Brush trains the splats, and [OpenCLIP](https://github.com/mlfoundations/open_clip) runs OpenAI's CLIP. You install them yourself; none of their code is in this repo.

MIT licence. The licence covers the code; please ask before reusing the pictures.
