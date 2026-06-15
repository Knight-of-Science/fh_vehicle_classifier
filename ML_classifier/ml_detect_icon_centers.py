from __future__ import annotations

import argparse
import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sample_maker import ICON_SCALE as RENDER_ICON_SCALE
from sample_maker import load_icon_assets as load_render_icon_assets


ROOT = Path(__file__).resolve().parent
KNOWN_ICONS_ROOT = ROOT / "known_icons"
MODEL_DIR = ROOT / "model_data"
DEFAULT_MODEL_PATH = MODEL_DIR / "icon_center_cnn.pt"

CHUNK_SIZE = 128
CHUNK_STRIDE = 64
OUTPUT_STRIDE = 2
OUTPUT_SIZE = CHUNK_SIZE // OUTPUT_STRIDE
GAUSSIAN_RADIUS = 1
GAUSSIAN_SIGMA = 0.75
DEFAULT_NMS_RADIUS = 3.5
DEFAULT_MATCH_RADIUS = 8.0
IMAGE_CACHE_LIMIT = 160
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class IconInstance:
    label: str
    x: float
    y: float


@dataclass(frozen=True)
class SampleImage:
    image_path: Path
    json_path: Path | None
    width: int
    height: int
    icons: tuple[IconInstance, ...]


@dataclass(frozen=True)
class ChunkRecord:
    sample_index: int
    x: int
    y: int
    has_positive: bool


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBlock(channels, channels, dilation=dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class IconCenterNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            ConvBlock(32, 64, stride=OUTPUT_STRIDE),
            ResidualBlock(64),
            ResidualBlock(64),
            ConvBlock(64, 96),
            ResidualBlock(96, dilation=2),
            ResidualBlock(96, dilation=2),
            ResidualBlock(96, dilation=4),
        )
        self.heat_head = nn.Sequential(
            ConvBlock(96, 96),
            nn.Conv2d(96, num_classes, kernel_size=1),
        )
        self.offset_head = nn.Sequential(
            ConvBlock(96, 96),
            nn.Conv2d(96, num_classes * 2, kernel_size=1),
        )
        nn.init.constant_(self.heat_head[-1].bias, -4.6)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.heat_head(features), self.offset_head(features)


class IconChunkDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SampleImage],
        records: Sequence[ChunkRecord],
        label_to_index: dict[str, int],
        augment: bool,
    ) -> None:
        self.samples = list(samples)
        self.records = list(records)
        self.label_to_index = label_to_index
        self.augment = augment
        self._image_cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records)

    def _image(self, sample_index: int) -> np.ndarray:
        if sample_index in self._image_cache:
            image = self._image_cache.pop(sample_index)
            self._image_cache[sample_index] = image
            return image

        image = read_bgr(self.samples[sample_index].image_path)
        self._image_cache[sample_index] = image
        while len(self._image_cache) > IMAGE_CACHE_LIMIT:
            self._image_cache.popitem(last=False)
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index]
        sample = self.samples[record.sample_index]
        chunk = crop_chunk(self._image(record.sample_index), record.x, record.y)
        image_tensor = chunk_to_tensor(chunk)
        if self.augment:
            image_tensor = augment_tensor(image_tensor)
        heatmap, offsets, offset_mask, num_pos = make_chunk_targets(
            sample,
            record.x,
            record.y,
            self.label_to_index,
        )
        return image_tensor, heatmap, offsets, offset_mask, torch.tensor(num_pos, dtype=torch.float32)


def icon_label_from_path(path: Path) -> str:
    label = path.stem
    if label.endswith("-act"):
        label = label[: -len("-act")]
    return label


def load_known_labels(icon_root: Path) -> list[str]:
    labels = []
    for path in sorted(icon_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = icon_label_from_path(path)
        if label.startswith("C-") or label.startswith("W-"):
            labels.append(label)
    labels = sorted(set(labels))
    if not labels:
        raise ValueError(f"No supported icon labels found under {icon_root}")
    return labels


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    if image.ndim != 3:
        raise ValueError(f"Expected a color image: {path}")
    if image.shape[2] == 3:
        return image
    if image.shape[2] == 4:
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        matte = np.zeros((1, 1, 3), dtype=np.float32)
        return np.clip(bgr * alpha + matte * (1.0 - alpha), 0, 255).astype(np.uint8)
    raise ValueError(f"Expected 3 or 4 image channels: {path}")


def parse_icon_instance(raw_icon: dict) -> IconInstance:
    center = raw_icon.get("center", {})
    x = center.get("x", raw_icon.get("center_x"))
    y = center.get("y", raw_icon.get("center_y"))
    if x is None or y is None:
        raise ValueError(f"Icon is missing center coordinates: {raw_icon}")
    label = raw_icon.get("label") or raw_icon.get("icon") or raw_icon.get("icon_file")
    if not label:
        raise ValueError(f"Icon is missing a label: {raw_icon}")
    label = Path(str(label)).stem
    if label.endswith("-act"):
        label = label[: -len("-act")]
    return IconInstance(label=label, x=float(x), y=float(y))


def load_sample_json(path: Path) -> SampleImage:
    payload = json.loads(path.read_text(encoding="utf-8"))
    image_path = path.parent / payload["image"]
    icons = tuple(parse_icon_instance(icon) for icon in payload.get("icons", []))
    width = int(payload.get("width", 0))
    height = int(payload.get("height", 0))
    if width <= 0 or height <= 0:
        image = read_bgr(image_path)
        height, width = image.shape[:2]
    return SampleImage(
        image_path=image_path,
        json_path=path,
        width=width,
        height=height,
        icons=icons,
    )


def load_sample_folder(path: Path) -> list[SampleImage]:
    json_paths = sorted(path.glob("screenshot_sample_*_icons.json"))
    if not json_paths:
        raise ValueError(f"No screenshot_sample_*_icons.json files found in {path}")
    return [load_sample_json(json_path) for json_path in json_paths]


def load_sample_folders(paths: Sequence[str]) -> list[SampleImage]:
    samples: list[SampleImage] = []
    for path in paths:
        samples.extend(load_sample_folder(Path(path)))
    return samples


def chunk_starts(length: int) -> list[int]:
    if length <= CHUNK_SIZE:
        return [0]
    starts = list(range(0, length - CHUNK_SIZE + 1, CHUNK_STRIDE))
    last = length - CHUNK_SIZE
    if starts[-1] != last:
        starts.append(last)
    return starts


def iter_chunk_origins(width: int, height: int) -> Iterable[tuple[int, int]]:
    for y in chunk_starts(height):
        for x in chunk_starts(width):
            yield x, y


def icons_in_chunk(sample: SampleImage, x: int, y: int, known_labels: set[str]) -> list[IconInstance]:
    icons = []
    for icon in sample.icons:
        if icon.label not in known_labels:
            continue
        if x <= icon.x < x + CHUNK_SIZE and y <= icon.y < y + CHUNK_SIZE:
            icons.append(icon)
    return icons


def build_chunk_records(
    samples: Sequence[SampleImage],
    known_labels: set[str],
    negative_ratio: float,
    rng: random.Random,
) -> list[ChunkRecord]:
    positives: list[ChunkRecord] = []
    negatives: list[ChunkRecord] = []
    for sample_index, sample in enumerate(samples):
        for x, y in iter_chunk_origins(sample.width, sample.height):
            has_positive = bool(icons_in_chunk(sample, x, y, known_labels))
            record = ChunkRecord(sample_index=sample_index, x=x, y=y, has_positive=has_positive)
            if has_positive:
                positives.append(record)
            else:
                negatives.append(record)

    if not positives:
        raise ValueError("Training data contains no chunk with a known icon center")

    if negative_ratio < 0:
        selected_negatives = negatives
    else:
        max_negatives = int(math.ceil(len(positives) * negative_ratio))
        rng.shuffle(negatives)
        selected_negatives = negatives[:max_negatives]

    records = positives + selected_negatives
    rng.shuffle(records)
    return records


def crop_chunk(image: np.ndarray, x: int, y: int) -> np.ndarray:
    height, width = image.shape[:2]
    chunk = np.zeros((CHUNK_SIZE, CHUNK_SIZE, 3), dtype=np.uint8)
    src_left = max(x, 0)
    src_top = max(y, 0)
    src_right = min(x + CHUNK_SIZE, width)
    src_bottom = min(y + CHUNK_SIZE, height)
    if src_left >= src_right or src_top >= src_bottom:
        return chunk

    dst_left = src_left - x
    dst_top = src_top - y
    dst_right = dst_left + (src_right - src_left)
    dst_bottom = dst_top + (src_bottom - src_top)
    chunk[dst_top:dst_bottom, dst_left:dst_right] = image[src_top:src_bottom, src_left:src_right]
    return chunk


def chunk_to_tensor(chunk_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(chunk_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
    return (tensor - 0.5) / 0.25


def augment_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if torch.rand(()) < 0.85:
        contrast = torch.empty(1).uniform_(0.85, 1.15).item()
        brightness = torch.empty(1).uniform_(-0.08, 0.08).item()
        tensor = tensor * contrast + brightness
    if torch.rand(()) < 0.35:
        tensor = tensor + torch.randn_like(tensor) * 0.025
    return tensor.clamp_(-2.0, 2.0)


def draw_gaussian(heatmap: torch.Tensor, class_index: int, center_x: int, center_y: int) -> None:
    for y in range(max(0, center_y - GAUSSIAN_RADIUS), min(OUTPUT_SIZE, center_y + GAUSSIAN_RADIUS + 1)):
        for x in range(max(0, center_x - GAUSSIAN_RADIUS), min(OUTPUT_SIZE, center_x + GAUSSIAN_RADIUS + 1)):
            dist_sq = float((x - center_x) ** 2 + (y - center_y) ** 2)
            value = math.exp(-dist_sq / (2.0 * GAUSSIAN_SIGMA * GAUSSIAN_SIGMA))
            if value > float(heatmap[class_index, y, x]):
                heatmap[class_index, y, x] = value


def make_chunk_targets(
    sample: SampleImage,
    chunk_x: int,
    chunk_y: int,
    label_to_index: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    class_count = len(label_to_index)
    heatmap = torch.zeros((class_count, OUTPUT_SIZE, OUTPUT_SIZE), dtype=torch.float32)
    offsets = torch.zeros((class_count, 2, OUTPUT_SIZE, OUTPUT_SIZE), dtype=torch.float32)
    offset_mask = torch.zeros((class_count, 1, OUTPUT_SIZE, OUTPUT_SIZE), dtype=torch.float32)
    num_pos = 0

    for icon in icons_in_chunk(sample, chunk_x, chunk_y, set(label_to_index)):
        local_x = icon.x - chunk_x
        local_y = icon.y - chunk_y
        grid_x_float = local_x / OUTPUT_STRIDE
        grid_y_float = local_y / OUTPUT_STRIDE
        grid_x = min(OUTPUT_SIZE - 1, max(0, int(grid_x_float)))
        grid_y = min(OUTPUT_SIZE - 1, max(0, int(grid_y_float)))
        class_index = label_to_index[icon.label]

        draw_gaussian(heatmap, class_index, grid_x, grid_y)
        if offset_mask[class_index, 0, grid_y, grid_x] > 0.5:
            continue
        offsets[class_index, 0, grid_y, grid_x] = grid_x_float - grid_x
        offsets[class_index, 1, grid_y, grid_x] = grid_y_float - grid_y
        offset_mask[class_index, 0, grid_y, grid_x] = 1.0
        num_pos += 1

    return heatmap, offsets, offset_mask, num_pos


def centernet_focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    target = target.float()
    pred = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos_inds = target.eq(1.0).float()
    neg_inds = target.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target, 4)

    pos_loss = torch.log(pred) * torch.pow(1.0 - pred, 2) * pos_inds
    neg_loss = torch.log(1.0 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds
    num_pos = pos_inds.sum()
    if num_pos < 1:
        return -neg_loss.sum()
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def offset_loss(
    offset_logits: torch.Tensor,
    offset_target: torch.Tensor,
    offset_mask: torch.Tensor,
) -> torch.Tensor:
    batch_size, channels, height, width = offset_logits.shape
    class_count = channels // 2
    offset_pred = torch.sigmoid(offset_logits.view(batch_size, class_count, 2, height, width))
    mask = offset_mask.expand_as(offset_pred)
    denominator = mask.sum().clamp_min(1.0)
    return nn.functional.smooth_l1_loss(offset_pred * mask, offset_target * mask, reduction="sum") / denominator


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_safe_args(args: argparse.Namespace) -> dict:
    safe: dict = {}
    for key, value in vars(args).items():
        if key == "func":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        elif isinstance(value, (list, tuple)):
            safe[key] = [str(item) for item in value]
        else:
            safe[key] = str(value)
    return safe


def save_checkpoint(path: Path, model: IconCenterNet, labels: Sequence[str], epoch: int, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": 2,
            "labels": list(labels),
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "config": {
                "chunk_size": CHUNK_SIZE,
                "chunk_stride": CHUNK_STRIDE,
                "output_stride": OUTPUT_STRIDE,
                "output_size": OUTPUT_SIZE,
                "gaussian_radius": GAUSSIAN_RADIUS,
                "train_args": json_safe_args(args),
            },
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[IconCenterNet, list[str], dict]:
    if not path.exists():
        raise FileNotFoundError(f"Model file does not exist: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    labels = [str(label) for label in checkpoint["labels"]]
    config = dict(checkpoint.get("config", {}))
    if int(config.get("chunk_size", CHUNK_SIZE)) != CHUNK_SIZE:
        raise ValueError("Model was trained with a different chunk size")
    if int(config.get("output_stride", OUTPUT_STRIDE)) != OUTPUT_STRIDE:
        raise ValueError("Model was trained with a different output stride")
    model = IconCenterNet(len(labels)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, labels, config


def train_command(args: argparse.Namespace) -> int:
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    samples = load_sample_folders(args.sample_folders)
    labels = load_known_labels(Path(args.known_icons))
    label_to_index = {label: index for index, label in enumerate(labels)}
    rng = random.Random(args.seed)
    records = build_chunk_records(samples, set(labels), args.negative_ratio, rng)
    dataset = IconChunkDataset(samples, records, label_to_index, augment=not args.no_augment)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = IconCenterNet(len(labels)).to(device)
    if args.init_model:
        init_model, init_labels, _init_config = load_checkpoint(Path(args.init_model), device)
        if init_labels != labels:
            raise ValueError(
                "Initial model labels do not match known icon labels. "
                f"init={init_labels}, current={labels}"
            )
        model.load_state_dict(init_model.state_dict())
        print(f"Initialized from model: {Path(args.init_model)}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    parameter_count = sum(param.numel() for param in model.parameters())
    positive_chunks = sum(1 for record in records if record.has_positive)
    print(
        f"Training {parameter_count:,} parameters on {len(samples)} image(s), "
        f"{len(records)} chunk(s), {positive_chunks} positive chunk(s), {len(labels)} class(es), device={device}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        heat_losses: list[float] = []
        reg_losses: list[float] = []
        positives = 0.0

        for images, heatmap, offsets, offset_mask, num_pos in loader:
            images = images.to(device, non_blocking=True)
            heatmap = heatmap.to(device, non_blocking=True)
            offsets = offsets.to(device, non_blocking=True)
            offset_mask = offset_mask.to(device, non_blocking=True)
            positives += float(num_pos.sum().item())

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                heat_logits, offset_logits = model(images)
                heat_loss = centernet_focal_loss(heat_logits, heatmap)
                reg_loss = offset_loss(offset_logits, offsets, offset_mask)
                loss = heat_loss + args.offset_weight * reg_loss

            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            heat_losses.append(float(heat_loss.detach().cpu()))
            reg_losses.append(float(reg_loss.detach().cpu()))

        print(
            f"epoch {epoch:03d}: heat_loss={np.mean(heat_losses):.4f} "
            f"offset_loss={np.mean(reg_losses):.4f} positives={int(positives)}"
        )

    save_checkpoint(Path(args.model), model, labels, args.epochs, args)
    print(f"Saved model: {Path(args.model)}")
    return 0


def decode_chunk_predictions(
    labels: Sequence[str],
    origin_x: int,
    origin_y: int,
    heat: torch.Tensor,
    offsets: torch.Tensor,
    threshold: float,
    max_per_chunk: int,
    width: int,
    height: int,
) -> list[dict]:
    pooled = nn.functional.max_pool2d(heat.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    keep = (heat >= threshold) & (heat == pooled)
    indices = torch.nonzero(keep, as_tuple=False)
    if indices.numel() == 0:
        return []

    scores = heat[indices[:, 0], indices[:, 1], indices[:, 2]]
    if scores.numel() > max_per_chunk:
        top_scores, top_indices = torch.topk(scores, k=max_per_chunk)
        indices = indices[top_indices]
        scores = top_scores

    class_count = len(labels)
    offsets = torch.sigmoid(offsets.view(class_count, 2, OUTPUT_SIZE, OUTPUT_SIZE))
    detections = []
    for row, score in zip(indices, scores):
        class_index = int(row[0])
        grid_y = int(row[1])
        grid_x = int(row[2])
        offset_x = float(offsets[class_index, 0, grid_y, grid_x])
        offset_y = float(offsets[class_index, 1, grid_y, grid_x])
        center_x = origin_x + (grid_x + offset_x) * OUTPUT_STRIDE
        center_y = origin_y + (grid_y + offset_y) * OUTPUT_STRIDE
        if center_x < 0 or center_y < 0 or center_x >= width or center_y >= height:
            continue
        detections.append(
            {
                "label": labels[class_index],
                "center": {"x": round(center_x, 3), "y": round(center_y, 3)},
                "score": round(float(score), 6),
            }
        )
    return detections


def nms_detections(detections: Sequence[dict], radius: float) -> list[dict]:
    radius_sq = radius * radius
    kept: list[dict] = []
    for detection in sorted(detections, key=lambda item: item["score"], reverse=True):
        label = detection["label"]
        x = float(detection["center"]["x"])
        y = float(detection["center"]["y"])
        suppress = False
        for previous in kept:
            if previous["label"] != label:
                continue
            px = float(previous["center"]["x"])
            py = float(previous["center"]["y"])
            if (x - px) ** 2 + (y - py) ** 2 <= radius_sq:
                suppress = True
                break
        if not suppress:
            kept.append(detection)
    kept.sort(key=lambda item: (item["center"]["y"], item["center"]["x"], item["label"]))
    return kept


def detect_image(
    model: IconCenterNet,
    labels: Sequence[str],
    image_path: Path,
    device: torch.device,
    threshold: float,
    nms_radius: float,
    batch_size: int,
    max_per_chunk: int,
    use_amp: bool,
) -> tuple[list[dict], int, int]:
    image = read_bgr(image_path)
    height, width = image.shape[:2]
    origins = list(iter_chunk_origins(width, height))
    detections: list[dict] = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(origins), batch_size):
            batch_origins = origins[start : start + batch_size]
            chunks = torch.stack(
                [chunk_to_tensor(crop_chunk(image, x, y)) for x, y in batch_origins],
                dim=0,
            ).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                heat_logits, offset_logits = model(chunks)
            heat_batch = torch.sigmoid(heat_logits).cpu()
            offset_batch = offset_logits.cpu()

            for row, (origin_x, origin_y) in enumerate(batch_origins):
                detections.extend(
                    decode_chunk_predictions(
                        labels,
                        origin_x,
                        origin_y,
                        heat_batch[row],
                        offset_batch[row],
                        threshold,
                        max_per_chunk,
                        width,
                        height,
                    )
                )

    return nms_detections(detections, nms_radius), width, height


def match_detections(
    ground_truth: Sequence[IconInstance],
    detections: Sequence[dict],
    radius: float,
) -> dict:
    radius_sq = radius * radius
    used_detection_indices: set[int] = set()
    matches = []
    misses = []

    for icon in ground_truth:
        best_index = None
        best_dist_sq = radius_sq
        for index, detection in enumerate(detections):
            if index in used_detection_indices or detection["label"] != icon.label:
                continue
            dx = float(detection["center"]["x"]) - icon.x
            dy = float(detection["center"]["y"]) - icon.y
            dist_sq = dx * dx + dy * dy
            if dist_sq <= best_dist_sq:
                best_dist_sq = dist_sq
                best_index = index
        if best_index is None:
            misses.append({"label": icon.label, "center": {"x": round(icon.x, 3), "y": round(icon.y, 3)}})
            continue
        used_detection_indices.add(best_index)
        matches.append(
            {
                "label": icon.label,
                "distance": round(math.sqrt(best_dist_sq), 3),
                "truth": {"x": round(icon.x, 3), "y": round(icon.y, 3)},
                "detection": detections[best_index],
            }
        )

    false_positives = [
        detection for index, detection in enumerate(detections) if index not in used_detection_indices
    ]
    precision = len(matches) / max(len(matches) + len(false_positives), 1)
    recall = len(matches) / max(len(ground_truth), 1)
    mean_error = float(np.mean([match["distance"] for match in matches])) if matches else None
    return {
        "matches": matches,
        "misses": misses,
        "false_positives": false_positives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mean_center_error": None if mean_error is None else round(mean_error, 3),
    }


def write_detection_json(
    path: Path,
    image_path: Path,
    width: int,
    height: int,
    detections: Sequence[dict],
    metrics: dict | None = None,
    debug_overlay_path: Path | None = None,
) -> None:
    payload = {
        "version": 2,
        "image": str(image_path),
        "width": width,
        "height": height,
        "chunk_size": CHUNK_SIZE,
        "chunk_stride": CHUNK_STRIDE,
        "output_stride": OUTPUT_STRIDE,
        "detections": list(detections),
    }
    if metrics is not None:
        payload["metrics"] = metrics
    if debug_overlay_path is not None:
        payload["debug_overlay"] = str(debug_overlay_path)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_overlay_icon_map(known_icons_root: Path) -> dict[str, object]:
    return {
        icon.label: icon
        for icon in load_render_icon_assets(known_icons_root, RENDER_ICON_SCALE)
    }


def alpha_blend_bgra(
    canvas_bgra: np.ndarray,
    icon_bgra: np.ndarray,
    center_x: float,
    center_y: float,
    anchor_x: float,
    anchor_y: float,
) -> None:
    left = int(round(center_x - anchor_x))
    top = int(round(center_y - anchor_y))
    right = left + icon_bgra.shape[1]
    bottom = top + icon_bgra.shape[0]

    clip_left = max(left, 0)
    clip_top = max(top, 0)
    clip_right = min(right, canvas_bgra.shape[1])
    clip_bottom = min(bottom, canvas_bgra.shape[0])
    if clip_left >= clip_right or clip_top >= clip_bottom:
        return

    icon_left = clip_left - left
    icon_top = clip_top - top
    icon_right = icon_left + (clip_right - clip_left)
    icon_bottom = icon_top + (clip_bottom - clip_top)

    src = icon_bgra[icon_top:icon_bottom, icon_left:icon_right].astype(np.float32) / 255.0
    dst = canvas_bgra[clip_top:clip_bottom, clip_left:clip_right].astype(np.float32) / 255.0

    src_alpha = src[:, :, 3:4]
    dst_alpha = dst[:, :, 3:4]
    out_alpha = src_alpha + dst_alpha * (1.0 - src_alpha)
    out_rgb_premul = src[:, :, :3] * src_alpha + dst[:, :, :3] * dst_alpha * (1.0 - src_alpha)
    out_rgb = np.divide(
        out_rgb_premul,
        np.maximum(out_alpha, 1e-6),
        out=np.zeros_like(out_rgb_premul),
        where=out_alpha > 0,
    )
    out = np.concatenate([out_rgb, out_alpha], axis=2)
    canvas_bgra[clip_top:clip_bottom, clip_left:clip_right] = np.clip(out * 255.0, 0, 255).astype(np.uint8)


def write_debug_overlay(
    path: Path,
    width: int,
    height: int,
    detections: Sequence[dict],
    overlay_icons: dict[str, object],
) -> None:
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    for detection in detections:
        icon = overlay_icons.get(str(detection["label"]))
        if icon is None:
            continue
        center = detection["center"]
        alpha_blend_bgra(
            canvas,
            icon.image_bgra,
            float(center["x"]),
            float(center["y"]),
            float(icon.anchor_x),
            float(icon.anchor_y),
        )
    if not cv2.imwrite(str(path), canvas):
        raise ValueError(f"Failed to write debug overlay: {path}")


def evaluate_samples(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, labels, _config = load_checkpoint(Path(args.model), device)
    use_amp = device.type == "cuda" and not args.no_amp
    samples = load_sample_folders(args.sample_folders)
    overlay_icons = load_overlay_icon_map(Path(args.known_icons)) if args.debug_overlay else None
    total_truth = 0
    total_matches = 0
    total_false_positives = 0
    errors: list[float] = []

    for sample in samples:
        detections, width, height = detect_image(
            model,
            labels,
            sample.image_path,
            device,
            args.threshold,
            args.nms_radius,
            args.batch_size,
            args.max_per_chunk,
            use_amp,
        )
        metrics = match_detections(sample.icons, detections, args.match_radius)
        output_path = sample.image_path.with_name(sample.image_path.stem + "_ml_detections.json")
        overlay_path = None
        if overlay_icons is not None:
            overlay_path = sample.image_path.with_name(sample.image_path.stem + "_ml_detections_overlay.png")
            write_debug_overlay(overlay_path, width, height, detections, overlay_icons)
        write_detection_json(output_path, sample.image_path, width, height, detections, metrics, overlay_path)

        total_truth += len(sample.icons)
        total_matches += len(metrics["matches"])
        total_false_positives += len(metrics["false_positives"])
        errors.extend(float(match["distance"]) for match in metrics["matches"])
        print(
            f"{sample.image_path.name}: precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} detections={len(detections)} "
            f"truth={len(sample.icons)}"
        )

    precision = total_matches / max(total_matches + total_false_positives, 1)
    recall = total_matches / max(total_truth, 1)
    mean_error = float(np.mean(errors)) if errors else None
    print(
        "summary: "
        f"precision={precision:.4f} recall={recall:.4f} "
        f"mean_center_error={mean_error if mean_error is not None else 'n/a'}"
    )
    return 0


def detect_command(args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    model, labels, _config = load_checkpoint(Path(args.model), device)
    use_amp = device.type == "cuda" and not args.no_amp
    image_path = Path(args.image)
    detections, width, height = detect_image(
        model,
        labels,
        image_path,
        device,
        args.threshold,
        args.nms_radius,
        args.batch_size,
        args.max_per_chunk,
        use_amp,
    )
    output_path = Path(args.output_json) if args.output_json else image_path.with_name(image_path.stem + "_ml_detections.json")
    overlay_path = Path(args.debug_overlay_path) if args.debug_overlay_path else None
    if args.debug_overlay and overlay_path is None:
        overlay_path = image_path.with_name(image_path.stem + "_ml_detections_overlay.png")
    if overlay_path is not None:
        overlay_icons = load_overlay_icon_map(Path(args.known_icons))
        write_debug_overlay(overlay_path, width, height, detections, overlay_icons)
    write_detection_json(output_path, image_path, width, height, detections, debug_overlay_path=overlay_path)
    print(f"Wrote {output_path} with {len(detections)} detections")
    if overlay_path is not None:
        print(f"Wrote {overlay_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or run a PyTorch icon-center detector on synthetic samples.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train on one or more sample_maker output folders.")
    train_parser.add_argument("sample_folders", nargs="+", help="Folders containing screenshot_sample_* files.")
    train_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Model output path.")
    train_parser.add_argument("--init-model", default=None, help="Optional checkpoint to initialize from.")
    train_parser.add_argument("--known-icons", default=str(KNOWN_ICONS_ROOT), help="Known icon image root.")
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--negative-ratio", type=float, default=1.5, help="Use -1 to keep every negative chunk.")
    train_parser.add_argument("--offset-weight", type=float, default=1.0)
    train_parser.add_argument("--weight-decay", type=float, default=0.0001)
    train_parser.add_argument("--grad-clip", type=float, default=2.0)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--device", default="auto")
    train_parser.add_argument("--seed", type=int, default=12345)
    train_parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA.")
    train_parser.add_argument("--no-augment", action="store_true", help="Disable lightweight color/noise augmentation.")
    train_parser.set_defaults(func=train_command)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate sample folders without training on them.")
    eval_parser.add_argument("sample_folders", nargs="+", help="Folders containing screenshot_sample_* files.")
    eval_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Model path.")
    eval_parser.add_argument("--threshold", type=float, default=0.35)
    eval_parser.add_argument("--nms-radius", type=float, default=DEFAULT_NMS_RADIUS)
    eval_parser.add_argument("--match-radius", type=float, default=DEFAULT_MATCH_RADIUS)
    eval_parser.add_argument("--batch-size", type=int, default=128)
    eval_parser.add_argument("--max-per-chunk", type=int, default=80)
    eval_parser.add_argument("--device", default="auto")
    eval_parser.add_argument("--known-icons", default=str(KNOWN_ICONS_ROOT), help="Known icon image root for overlays.")
    eval_parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Write transparent PNGs containing the detected icons only.",
    )
    eval_parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA.")
    eval_parser.set_defaults(func=evaluate_samples)

    detect_parser = subparsers.add_parser("detect", help="Detect icons in an image using a trained model.")
    detect_parser.add_argument("image", help="Input screenshot path.")
    detect_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Model path.")
    detect_parser.add_argument("--output-json", default=None, help="Detection JSON output path.")
    detect_parser.add_argument("--threshold", type=float, default=0.35)
    detect_parser.add_argument("--nms-radius", type=float, default=DEFAULT_NMS_RADIUS)
    detect_parser.add_argument("--batch-size", type=int, default=128)
    detect_parser.add_argument("--max-per-chunk", type=int, default=80)
    detect_parser.add_argument("--device", default="auto")
    detect_parser.add_argument("--known-icons", default=str(KNOWN_ICONS_ROOT), help="Known icon image root for overlays.")
    detect_parser.add_argument(
        "--debug-overlay",
        action="store_true",
        help="Write a transparent PNG containing the detected icons only.",
    )
    detect_parser.add_argument("--debug-overlay-path", default=None, help="Override debug overlay output path.")
    detect_parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA.")
    detect_parser.set_defaults(func=detect_command)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
