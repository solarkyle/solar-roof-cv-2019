# Automatic Solar Quote: satellite roof segmentation (2019)

**Historical project, preserved as it was built in 2019. TF1/fastai-v1 era. Not maintained.**

![Hand-labeled roof masks colored by compass direction](docs/mask-preview.png)

## Problem

Quoting residential solar by hand is slow: someone looks at a roof, figures out which planes face which way, estimates usable area, and prices a system. The idea here was to automate the first step. Given an address, pull the satellite tile and have a model segment the roof into planes labeled by compass orientation (the direction a plane faces determines its solar production), plus flat roofs and the trees that shade them. This repo is the computer vision core of that idea. The quoting math (panel counts, production, price) never made it into this snapshot, so I do not claim it here.

## System

The project sits on top of the DeepRoof work from UMass Amherst (Lee et al., KDD 2019), which released a dataset of satellite tiles annotated with roof polygons. My working copy also vendored Matterport's Mask R-CNN (TF1/Keras) with a 20-class building config from that lineage. Neither is redistributed here; see the license note.

What the notebooks actually show:

- **Dataset creation.** Roof planes, flat roofs, and trees were labeled as polygons in the VGG Image Annotator (VIA), each plane tagged with its azimuth in degrees. Azimuths get binned into 16 compass classes (N, NNE, ... NNW), giving 20 classes total with background, flat, dome, and tree. `mask_maker_and_cleaner.ipynb` rasterizes the polygons into per-pixel class masks (the PNGs in `masks/`) and prunes images that ended up without a mask.
- **Model.** `training_asq.ipynb` reframes the problem as semantic segmentation: a fastai v1 U-Net with a ResNet-34 encoder, ImageNet normalization, flip/lighting/zoom augmentation, progressive resizing from 128 up to full 512 resolution, fp16 at the end, with an accuracy metric that ignores background.
- **Direction-aware loss.** `KyleLoss` is a per-pixel cross entropy where, for pixels whose ground truth is a compass class, predictions that land 1, 2, or 3 class indices away from the truth get their loss multiplied by 0.5, 0.75, or 0.95. Confusing NNE with NE is a smaller mistake than confusing it with SW, and the loss reflects that. One honest caveat: it works on class indices, so it does not wrap around the compass at north.
- **Debugging.** `diverges.ipynb` is the notebook where I chased a diverging loss by printing raw tensors mid-forward-pass.

No evaluation metrics survive in the saved outputs (the last training cell ends in a KeyboardInterrupt), so I make no accuracy claims.

## What I did by hand

I hand-labeled homes in VIA: tracing each roof plane, assigning its azimuth, and outlining trees and flat roofs. The annotation file here holds 39 of those homes with 611 polygons, and `masks/` holds 70 rasterized label masks. The cleaning notebook shows the unglamorous part: reconciling image and mask sets and deleting orphans.

## What I would do differently today

- Regress sin/cos of azimuth instead of 16 bins with adjacency down-weighting. That handles the wrap at north correctly and is the standard fix for circular targets.
- Keep a fixed held-out test set and report numbers. This snapshot trained on a random 10 percent split and was judged by eye.
- Output vector geometry (plane polygons with pitch and azimuth) rather than pixel masks, since the downstream quoting math needs areas and angles, not pixels.

## Repo contents

- `notebooks/training_asq.ipynb` - U-Net training with the custom loss (outputs cleared)
- `notebooks/mask_maker_and_cleaner.ipynb` - polygon-to-mask rasterization and dataset cleanup
- `notebooks/diverges.ipynb` - loss debugging session
- `annotations/via_region_data.json` - VIA polygons for the homes I labeled
- `masks/` - 70 per-pixel class masks (PNG, class index per pixel)
- `docs/mask-preview.png` - colorized montage rendered from the masks

Filenames are OpenStreetMap way IDs. The raw satellite tiles are not included because they are provider imagery I cannot redistribute; the masks and annotations are my own labeling work.

## License

My code and annotations: MIT, Kyle B. Matterport's Mask R-CNN is MIT, copyright Matterport Inc., and is not vendored here. The DeepRoof dataset and tooling belong to its authors (Lee et al., UMass Amherst) and are likewise referenced, not redistributed.
