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

`detect_overlapping_map_icons.py` currently only functions on a cropped input and does not yet perform full vehicle classification. Full classification from arbitrary map intel screenshots will be enabled in a future update.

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

`detect_overlapping_map_icons.py` debug output:

![Overlapping map icon classifier debug output](example/quad_crew_1_classify_stack.png)

Extracted vehicle seat map:

![BPTruckC_R-1_Hauler extracted seat map](extracted-seat-maps/Truck/BPTruckC_R-1_Hauler.svg)
