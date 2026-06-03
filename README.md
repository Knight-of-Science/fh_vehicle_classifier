<img src="screenshots/labeled_frontline.png" alt="kos_version_ingame" width="700"/>

Annotated map intelligence screenshot from **Foxhole**.

# Foxhole Vehicle Classifier

### This project is part of a wider group of Foxhole-related projects by Knight of Science.
- **fh_kos_mods_builder** - (Not yet uploaded) Cooks output from the projects below in **Unreal Engine 4.24** to create finished `.pak` mod files for my mods. Project is intended as a reference for others to make mod development easier for those new to the Foxhole texture, style, and localization modding scene.
    - **fh_map_mod_assembler** - (Not yet uploaded) Combines and modifies layers from [Knight-of-Science/fh_map_exporter](https://github.com/Knight-of-Science/fh_map_exporter) to produce final map textures for multiple variants for my [map mod](https://knight-of-science.itch.io/improved-map-mod-kos-edit).
        - **[fh_map_exporter](https://github.com/Knight-of-Science/fh_map_exporter)** - Fork of [Tsekho/fh_map_exporter](https://github.com/Tsekho/fh_map_exporter/tree/main) that generates map layers from level geometry enhanced by custom depth band coloring.

    - **fh_mapstyle_and_renames_mod_assembler** - (Not yet uploaded) Modifies `.uasset` (Style) and `.locres` (localization) files to produce raw variants of [ImprovedMapStyle](https://knight-of-science.itch.io/improved-zoom) and [AmusingRenames](https://knight-of-science.itch.io/amusing-renames-mod) mods.

- [**fh_vehicle_classifier**](https://github.com/Knight-of-Science/fh_vehicle_classifier) - **This project.** Identifies Foxhole vehicles from map intel screenshots through computer vision. Intended as a tool to summarize exciting vehicle battles without needing to enter the region first.

## Objective

This project aims to identify vehicles from intel map screenshots from the multiplayer game [**Foxhole**](https://store.steampowered.com/app/505460/Foxhole/).

Specifically, I want to detect infantry and vehicle icons, compare their relative positions against extracted vehicle seat offsets, and determine the best matching vehicle type, facing azimuth, and occupied seats.


## No Game Assets In Repository

This repository does not host original Foxhole game assets. It may include derived or approximated textures generated for image recognition and debugging. For best local results, export your own game assets into `./game-assets/` with FModel and run `process_map_icons.py`.

## How It Works
The project is built around three Python programs:

- `extract_vehicle_seats.py` extracts vehicle data and seat offsets from game `.uasset` files exported with FModel and located in `./game-assets`. These extracted seat maps provide the reference geometry used to match observed map icon layouts to specific vehicles.
- `process_map_icons.py` processes locally exported map icon textures from `./game-assets` into detector-ready recognition textures in `./processed-map-icons`. Running it on your own FModel-exported game assets produces more accurate detection and more readable debug visualizations.
- `detect_overlapping_map_icons.py` is a computer vision overlap analyzer that attempts to detect the centers of infantry and vehicle map icons, including cases where multiple icons overlap in a small cluster.

Together, these tools are intended to connect raw map intel pixels to structured vehicle occupancy predictions.

## Current Status

- `process_map_icons.py` is fully functional for processing locally exported Foxhole map icon textures into detector-ready masks, approximations, and metadata.
- `extract_vehicle_seats.py` extracts seat data for most vehicle types from exported game assets, including a more complicated tripod gunner seat case used by certain Halftrack variants.
- `detect_overlapping_map_icons.py` currently only functions on a cropped input and does not yet perform full vehicle classification. Full classification from arbitrary map intel screenshots will be enabled in a future update.

## Overlap Detection Algorithm

`detect_overlapping_map_icons.py` treats an intel-map cluster as a stack of semi-transparent icon templates. Each template is split into fractional masks for border, fill, empty, visible, and high-alpha pixels. Border pixels carry much of the useful signal because they preserve icon shape even when fills overlap, while fill pixels help estimate how many icon layers are present inside a foreground blob.

The detector first converts the observed crop into evidence maps:

- **Blob/foreground** is a coarse mask of pixels that differ from the median background color sampled from the crop edges. Very small connected components are discarded.
- **T, top border evidence** marks dark foreground pixels that look like visible black icon outlines.
- **U, under-fill-border evidence** marks pixels close to the expected color of an icon fill composited over an icon border. This is used for borders that are not visible on top, but are still implied under one fill layer.
- **D, fill-depth evidence** estimates how much filled icon material exists inside each foreground component by comparing local grayscale values against that component's darkest pixels, capped at `SAT`.
- **E, empty/outside evidence** is the inverse of the foreground mask and is used to penalize template material placed on background.

Candidate generation is deliberately broad. For each icon template, the detector tries possible centers on a `GRID_STRIDE` pixel grid, clips the template to the crop bounds, computes a static placement score, keeps only positive placements, applies per-icon non-maximum suppression with `NMS_RADIUS`, and keeps the strongest `STATIC_TOP_N` placements. This static phase does not know the final layer order; it is only a fast prefilter to avoid beam-searching every possible center.

The static score rewards border pixels on `T`, border pixels on `U`, and fill pixels that explain `D`. It penalizes border or fill outside the foreground blob, and also penalizes border pixels on `U` because a truly exposed top border should not be claiming evidence that looks like a border under fill. These static weights are useful for candidate selection, but the more important decision happens during layered hypothesis scoring.

A hypothesis stores selected candidate indices, their current layer order, and three accumulated prediction maps:

- `fill_count` tracks how much fill has already been placed at each pixel.
- `top_pred` tracks visible top-border pixels already explained by the current stack.
- `u1_pred` tracks border pixels explained as being under exactly one fill layer.

When a candidate is applied, its border is interpreted according to the amount of fill already above that pixel. If there is little or no fill above it, the border contributes to predicted top-border evidence. If there is about one layer of fill above it, the border contributes to predicted under-one-border evidence. After those border predictions are updated, the candidate's fill is added into `fill_count`, capped by `SAT`.

This is why insertion order matters. Adding a candidate on top of the stack and adding the same candidate underneath existing picks can produce different `top_pred`, `u1_pred`, fill coverage, and penalties. When beam search considers adding a candidate, it tries inserting that candidate at every possible layer index in the current hypothesis, replays the whole stack for each insertion position, and keeps the insertion position with the best positive gain. The printed "Detection/insertion order" is the order in which candidates were discovered, while "Final layer order" is the resulting draw stack after those insertions.

The marginal score for an insertion rewards new, not-yet-explained evidence:

- **Top border gain** rewards candidate border pixels that explain `T` while still exposed above existing fill, and avoids double-crediting `top_pred` already covered by previous picks.
- **Under-one border gain** rewards candidate border pixels that explain `U` when the current stack has approximately one fill layer above them, and avoids double-crediting `u1_pred`.
- **Fill-depth gain** rewards fill pixels that reduce the gap between `fill_count` and `D`.
- **Border outside blob** and **fill outside blob** penalize visible template material placed on background.
- **Over-cover** penalizes adding more fill over pixels that already look like under-fill-border evidence.
- **Border-over-U** penalizes exposed border pixels placed on `U`, because that evidence belongs to a border underneath fill rather than a fresh top border.
- **Duplicate** and **icon cost** discourage near-identical repeated placements and weak extra icons.

Beam search repeats this insertion process up to `MAX_ICONS`, keeps only the best `BEAM_WIDTH` hypotheses, deduplicates hypotheses that contain the same candidate set, and stops when no insertion improves the score enough to satisfy `MIN_IMPROVEMENT`. The result is a short list of plausible icon stacks rather than a single greedy sequence.

The final verification pass then renders the best hypotheses back over the estimated background and compares them to the original crop. It tries a few draw orders for each hypothesis, including the stored order, reversed order, and vertical center order, then scores RGB error with extra weight on high-alpha border pixels. It also penalizes unexplained `T`, unexplained `U`, and mismatch between predicted fill depth and `D`. This RGB recomposition step is a sanity check that the score-map explanation still looks like the source pixels.

For tuning, compare the debug columns `top`, `u1`, `fill`, `over`, and `border-over-u` with the final RGB recomposition. Good matches usually come from balancing positive evidence and penalties: stronger top-border weights favor crisp visible outlines, stronger under-one weights recover buried icons, stronger outside-blob penalties reject offset templates, and stronger duplicate or icon-cost penalties make the search more conservative.

As the project accumulates labeled examples, machine-learning-assisted calibration may be useful for tuning both the scoring weights and the foreground/background separation parameters. Synthetic labeled icon stacks may also be useful training data because their true centers, layer order, and per-pixel ownership are known.

## Roadmap
Completed:
- [x] Extract most vehicle seat offsets from game assets.
    - [x] Handle special tripod gunner seat on certain Halftrack vehicles
- [x] Proof of concept detect icons present in cropped screenshot.
- [x] Remove need for map icon textures to be shared in repo by using derived textures / approximations when extracted assets are not present.

Planned:
- [ ] Detect multiple groups of icons for the same input, discarding lone infantry and uncrewed vehicles.
- [ ] Correlate detected icon centers with `seat-maps` to classify vehicle type, azimuth, and crewed seats.
- [ ] Support detections for crewed vehicles of both teams, understanding that vehicles cannot have crew of the opposite team.
- [ ] Support input screenshots that aren't fully zoomed in by automatically detecting input zoom scale.
- [ ] Support input screenshots that contain map HUD by detecting and ignoring HUD shaped blobs.
- [ ] Extract and make use of seat exit location in addition to seat locations to detect vehicles where the crew has dismounted but not moved relative to the vehicle, using binoculars or repairing for example.

Considering:
- [ ] Use a ML model to train match scoring coefficients and foreground detection coefficients.
    - I'd generate labeled data automatically from a collection of icons and feed that into the trainer

## Examples

`detect_overlapping_map_icons.py` debug output after being ran on an R-1 Hauler with 1 driver and 3 passengers:

![Overlapping map icon classifier debug output](example/quad_crew_1_classify_stack.png)

---

Reference extracted vehicle seat-map visualization for an R-1 Hauler. Seat colors purely for distinguishing seat function and not related to team.

![BPTruckC_R-1_Hauler extracted seat map](extracted-seat-maps/Truck/BPTruckC_R-1_Hauler.svg)
