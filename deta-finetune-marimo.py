# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "transformers==4.50.3",
#     "torch",
#     "torchvision",
#     "pytorch-lightning",
#     "marimo",
#     "timm",
#     "pycocotools",
#     "albumentations",
# ]
# ///

import marimo

__generated_with = "0.13.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md("""
    # DETA Swin-Large Fine-tuning — Occluded Person Detection

    Custom PyTorch Lightning training loop for `jozhang97/deta-swin-large`.
    - Dataset: COCO format, local path
    - Classes: 90 (COCO default, no head reshape needed)
    - Augmentation: torchvision.transforms.v2
    - GPU: RTX 3090 (24GB)
    """)
    return (mo,)


@app.cell
def _():
    import os
    import json
    from pathlib import Path

    # ── CONFIG ──────────────────────────────────────────────────────────────
    COCO_ROOT = Path("/path/to/your/coco/dataset")  # ← update this
    TRAIN_ANN = COCO_ROOT / "annotations" / "train.json"
    VAL_ANN = COCO_ROOT / "annotations" / "val.json"
    TRAIN_IMG_DIR = COCO_ROOT / "train"
    VAL_IMG_DIR = COCO_ROOT / "val"

    MODEL_CHECKPOINT = "jozhang97/deta-swin-large"
    NUM_CLASSES = 90          # keeping COCO classes
    NUM_QUERIES = 900         # DETA default
    BATCH_SIZE = 2            # 3090 with Swin-Large: adjust as VRAM allows
    GRADIENT_ACCUMULATE = 4   # effective batch = 8
    MAX_EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    WARMUP_EPOCHS = 2
    IMAGE_SIZE = 800          # longest edge; shortest edge auto-scaled
    SEED = 42
    OUTPUT_DIR = "./deta-occluded-person"

    import torch
    torch.manual_seed(SEED)
    return (
        BATCH_SIZE,
        COCO_ROOT,
        GRADIENT_ACCUMULATE,
        IMAGE_SIZE,
        LR,
        MAX_EPOCHS,
        MODEL_CHECKPOINT,
        NUM_CLASSES,
        NUM_QUERIES,
        OUTPUT_DIR,
        Path,
        SEED,
        TRAIN_ANN,
        TRAIN_IMG_DIR,
        VAL_ANN,
        VAL_IMG_DIR,
        WARMUP_EPOCHS,
        WEIGHT_DECAY,
        json,
        os,
        torch,
    )


@app.cell
def _():
    import mo

    mo.md("""
    ## Dataset & COCO Loading
    """)
    return (mo,)


@app.cell
def _():
    from pycocotools.coco import COCO
    from PIL import Image
    from pathlib import Path

    import torch
    from torch.utils.data import Dataset


    class CocoObjectDetectionDataset(Dataset):
        """
        Minimal COCO dataset that returns (image, target) dicts compatible
        with DetaForObjectDetection.

        target = {
            "image_id": int,
            "annotations": [
                {"id": ann_id, "category_id": cat_id, "bbox": [x, y, w, h], ...}
            ]
        }

        The DetaImageProcessor expects targets in this format for training.
        """

        def __init__(self, ann_path: str, img_dir: str):
            self.coco = COCO(ann_path)
            self.img_ids = list(sorted(self.coco.imgs.keys()))
            self.img_dir = Path(img_dir)
            self.cat_ids = sorted(self.coco.cats.keys())

        def __len__(self):
            return len(self.img_ids)

        def __getitem__(self, idx):
            img_id = self.img_ids[idx]
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            annotations = self.coco.loadAnns(ann_ids)
            img_info = self.coco.loadImgs(img_id)[0]

            img_path = self.img_dir / img_info["file_name"]
            image = Image.open(img_path).convert("RGB")

            target = {
                "image_id": img_id,
                "annotations": annotations,
            }
            return image, target

        @property
        def id2label(self):
            return {k: v["name"] for k, v in self.coco.cats.items()}

        @property
        def label2id(self):
            return {v: k for k, v in self.id2label.items()}

    return (CocoObjectDetectionDataset,)


@app.cell
def _():
    import mo

    mo.md("""
    ## Augmentation with torchvision.transforms.v2

    Heavy occlusion benefits from:
    - **RandomErasing** — simulates occlusion by blanking patches
    - **ColorJitter** — robustness to lighting
    - **RandomHorizontalFlip** — standard
    - **RandomResize** (via the image processor) — multi-scale training

    For more aggressive augmentation, consider albumentations (Mosaic, MixUp,
    CopyPaste) — swap this out if needed.
    """)
    return (mo,)


@app.cell
def _():
    import torch
    import torchvision.transforms.v2 as T
    from torchvision.transforms.v2 import functional as F


    class DetectionTransform:
        """
        Applies augmentation to image, then delegates box resizing to
        the DetaImageProcessor. We only do pixel-level transforms here.
        """

        def __init__(self):
            self.augment = T.Compose([
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomErasing(p=0.5, scale=(0.02, 0.3), ratio=(0.3, 3.3), value="random"),
                T.ToImage(),           # required before ToDtype
                T.ToDtype(torch.float32, scale=True),
            ])
            # For eval: just normalize
            self.eval_transform = T.Compose([
                T.ToImage(),
                T.ToDtype(torch.float32, scale=False),
            ])

        def __call__(self, image, target=None, is_train=True):
            if is_train:
                image = self.augment(image)
            else:
                image = self.eval_transform(image)
            return image, target

    return (DetectionTransform, T, F)


@app.cell
def _():
    import mo

    mo.md("""
    ## Custom Collation

    The DetaImageProcessor handles both image preprocessing and target encoding.
    We use it inside the collate_fn to convert raw PIL images + COCO annotations
    into model-ready tensors.
    """)
    return (mo,)


@app.cell
def _():
    from transformers import AutoImageProcessor

    import torch

    def make_collate_fn(image_processor, is_train=True):
        def collate_fn(batch):
            images = [item[0] for item in batch]
            targets = [item[1] for item in batch]

            # image_processor encodes images + annotations into tensors
            encoding = image_processor(
                images=images,
                annotations=targets,
                return_tensors="pt",
            )
            pixel_values = encoding["pixel_values"]
            # Remove keys not expected by the model
            for k in ["pixel_mask"]:
                if k in encoding:
                    del encoding[k]
            return pixel_values, encoding
        return collate_fn

    return (make_collate_fn, AutoImageProcessor)


@app.cell
def _():
    import mo

    mo.md("""
    ## PyTorch Lightning Module
    """)
    return (mo,)


@app.cell
def _():
    import pytorch_lightning as pl
    import torch
    import torch.nn.functional as F
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import AutoModelForObjectDetection
    from transformers.models.deta.modeling_deta import DetrForObjectOutput
    import math


    class DetaLightning(pl.LightningModule):
        def __init__(
            self,
            model_name: str = "jozhang97/deta-swin-large",
            lr: float = 1e-4,
            weight_decay: float = 1e-4,
            warmup_epochs: int = 2,
            max_epochs: int = 50,
            num_labels: int = 90,
        ):
            super().__init__()
            self.save_hyperparameters()

            # Load the model with the correct number of labels
            self.model = AutoModelForObjectDetection.from_pretrained(
                model_name,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
            )

            # If num_labels matches the checkpoint, this loads weights cleanly.
            # If it differs, the classification heads are randomly initialized
            # while the backbone + transformer weights are preserved.

            self.lr = lr
            self.weight_decay = weight_decay
            self.warmup_epochs = warmup_epochs
            self.max_epochs = max_epochs
            self.num_labels = num_labels

        def forward(self, pixel_values, pixel_mask=None, **kwargs):
            return self.model(pixel_values=pixel_values, pixel_mask=pixel_mask, **kwargs)

        def training_step(self, batch, batch_idx):
            pixel_values, encoding = batch
            outputs = self.model(
                pixel_values=pixel_values,
                labels=encoding["labels"],
            )
            loss = outputs.loss
            self.log("train_loss", loss, prog_bar=True, sync_dist=True)
            return loss

        def validation_step(self, batch, batch_idx):
            pixel_values, encoding = batch
            outputs = self.model(
                pixel_values=pixel_values,
                labels=encoding["labels"],
            )
            loss = outputs.loss
            self.log("val_loss", loss, prog_bar=True, sync_dist=True)
            return loss

        def configure_optimizers(self):
            # Distinguishing backbone (Swin) vs decoder/heads for different LR
            backbone_params = []
            other_params = []
            for name, param in self.model.named_parameters():
                if "backbone" in name or "swin" in name.lower():
                    backbone_params.append(param)
                else:
                    other_params.append(param)

            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": self.lr * 0.1},
                    {"params": other_params, "lr": self.lr},
                ],
                weight_decay=self.weight_decay,
            )

            # Cosine annealing with warmup
            def lr_lambda(epoch):
                if epoch < self.warmup_epochs:
                    return (epoch + 1) / self.warmup_epochs
                progress = (epoch - self.warmup_epochs) / max(
                    1, self.max_epochs - self.warmup_epochs
                )
                return max(0, 0.5 * (1 + math.cos(math.pi * progress)))

            scheduler = {
                "scheduler": LambdaLR(optimizer, lr_lambda),
                "interval": "epoch",
                "frequency": 1,
            }
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

    return (DetaLightning,)


@app.cell
def _():
    import mo

    mo.md("""
    ## DataModule
    """)
    return (mo,)


@app.cell
def _(
    BATCH_SIZE,
    CocoObjectDetectionDataset,
    DetectionTransform,
    TRAIN_ANN,
    TRAIN_IMG_DIR,
    VAL_ANN,
    VAL_IMG_DIR,
    make_collate_fn,
    AutoImageProcessor,
    MODEL_CHECKPOINT,
):
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader, default_collate
    from pycocotools.coco import COCO
    from transformers import AutoImageProcessor


    class DetaDataModule(pl.LightningDataModule):
        def __init__(
            self,
            train_ann: str,
            train_img_dir: str,
            val_ann: str,
            val_img_dir: str,
            model_name: str = "jozhang97/deta-swin-large",
            batch_size: int = 2,
            num_workers: int = 4,
            image_size: int = 800,
        ):
            super().__init__()
            self.train_ann = train_ann
            self.train_img_dir = train_img_dir
            self.val_ann = val_ann
            self.val_img_dir = val_img_dir
            self.model_name = model_name
            self.batch_size = batch_size
            self.num_workers = num_workers
            self.image_size = image_size
            self.image_processor = None

        def setup(self, stage=None):
            self.image_processor = AutoImageProcessor.from_pretrained(
                self.model_name,
                size={"longest_edge": self.image_size},
                do_resize=True,
            )
            self.collate_fn = make_collate_fn(self.image_processor, is_train=True)
            self.val_collate_fn = make_collate_fn(self.image_processor, is_train=False)

            self.train_dataset = CocoObjectDetectionDataset(
                self.train_ann, self.train_img_dir
            )
            self.val_dataset = CocoObjectDetectionDataset(
                self.val_ann, self.val_img_dir
            )

        def train_dataloader(self):
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
                pin_memory=True,
                persistent_workers=True,
            )

        def val_dataloader(self):
            return DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=self.val_collate_fn,
                pin_memory=True,
                persistent_workers=True,
            )

    return (DetaDataModule,)


@app.cell
def _():
    import mo

    mo.md("""
    ## Training

    Run this cell to kick off training. Adjust `MAX_EPOCHS`, `BATCH_SIZE`,
    etc. in the config cell above.
    """)
    return (mo,)


@app.cell
def _(
    BATCH_SIZE,
    DetaDataModule,
    DetaLightning,
    GRADIENT_ACCUMULATE,
    IMAGE_SIZE,
    LR,
    MAX_EPOCHS,
    MODEL_CHECKPOINT,
    NUM_CLASSES,
    OUTPUT_DIR,
    TRAIN_ANN,
    TRAIN_IMG_DIR,
    VAL_ANN,
    VAL_IMG_DIR,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
    DetectionTransform,
    SEED,
):
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import (
        ModelCheckpoint,
        LearningRateMonitor,
        EarlyStopping,
    )
    from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
    import torch

    # ── Data ──
    datamodule = DetaDataModule(
        train_ann=str(TRAIN_ANN),
        train_img_dir=str(TRAIN_IMG_DIR),
        val_ann=str(VAL_ANN),
        val_img_dir=str(VAL_IMG_DIR),
        model_name=MODEL_CHECKPOINT,
        batch_size=BATCH_SIZE,
        num_workers=4,
        image_size=IMAGE_SIZE,
    )

    # ── Model ──
    model = DetaLightning(
        model_name=MODEL_CHECKPOINT,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        max_epochs=MAX_EPOCHS,
        num_labels=NUM_CLASSES,
    )

    # ── Callbacks ──
    checkpoint = ModelCheckpoint(
        dirpath=OUTPUT_DIR / "checkpoints",
        monitor="val_loss",
        save_top_k=3,
        mode="min",
        filename="deta-{epoch:02d}-val_loss:{val_loss:.4f}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=10,
        mode="min",
        verbose=True,
    )

    # ── Trainer ──
    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",       # picks GPU automatically
        devices=1,                # single 3090
        precision="16-mixed",     # FP16 on 3090
        accumulate_grad_batches=GRADIENT_ACCUMULATE,
        gradient_clip_val=0.1,
        callbacks=[checkpoint, lr_monitor, early_stop],
        logger=TensorBoardLogger(OUTPUT_DIR, name="logs"),
        log_every_n_steps=10,
        val_check_interval=1.0,    # validate every epoch
        deterministic=False,       # faster; set True for reproducibility
    )

    # ── Go ──
    trainer.fit(model, datamodule=datamodule)

    # ── Save final model ──
    best_path = checkpoint.best_model_path
    print(f"Best checkpoint: {best_path}")

    model.model.save_pretrained(OUTPUT_DIR / "final_model")
    datamodule.image_processor.save_pretrained(OUTPUT_DIR / "final_model")
    print(f"Saved final model to {OUTPUT_DIR / 'final_model'}")

    return (trainer, model, datamodule, checkpoint, best_path)


@app.cell
def _():
    import mo

    mo.md("""
    ## Inference — Quick Test

    Load the fine-tuned model and run inference on a test image.
    """)
    return (mo,)


@app.cell
def _(OUTPUT_DIR, torch, Image):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    from PIL import ImageDraw

    import torch

    model_dir = OUTPUT_DIR / "final_model"

    processor = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForObjectDetection.from_pretrained(model_dir)
    model.eval()

    # ── Run on a test image ──
    test_image_path = "/path/to/test/image.jpg"  # ← update
    image = Image.open(test_image_path).convert("RGB")

    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # Post-process: convert boxes to (xmin, ymin, xmax, ymax)
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=0.3
    )[0]

    # Draw
    draw = ImageDraw.Draw(image)
    for score, label, box in zip(
        results["scores"], results["labels"], results["boxes"]
    ):
        if score < 0.3:
            continue
        box = [int(b) for b in box.tolist()]
        label_name = model.config.id2label[label.item()]
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0], box[1] - 10), f"{label_name}: {score:.2f}", fill="red")

    display(image)

    return (
        processor,
        model,
        results,
        outputs,
        draw,
        AutoImageProcessor,
        AutoModelForObjectDetection,
        ImageDraw,
    )


@app.cell
def _(mo):
    mo.md("""
    ## COCO mAP Evaluation

    Evaluate on the validation set using pycocotools.
    """)
    return (mo,)


@app.cell
def _(
    VAL_ANN,
    COCO_ROOT,
    torch,
    AutoImageProcessor,
    AutoModelForObjectDetection,
    OUTPUT_DIR,
    CocoObjectDetectionDataset,
    DataLoader,
):
    import json
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from tqdm import tqdm

    processor = AutoImageProcessor.from_pretrained(OUTPUT_DIR / "final_model")
    model = AutoModelForObjectDetection.from_pretrained(OUTPUT_DIR / "final_model")
    model = model.cuda().eval()

    val_dataset = CocoObjectDetectionDataset(
        str(VAL_ANN),
        str(COCO_ROOT / "val"),
    )

    all_results = []

    for idx in tqdm(range(len(val_dataset)), desc="Evaluating"):
        image, target = val_dataset[idx]
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        image_id = target["image_id"]
        orig_w = image.width
        orig_h = image.height
        target_sizes = torch.tensor([[orig_h, orig_w]], device=outputs.logits.device)

        results = processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=0.05
        )[0]

        for score, label, box in zip(
            results["scores"].cpu().tolist(),
            results["labels"].cpu().tolist(),
            results["boxes"].cpu().tolist(),
        ):
            if score < 0.05:
                continue
            # COCO expects [x, y, w, h] format
            x, y, w, h = box[0], box[1], box[2] - box[0], box[3] - box[1]
            all_results.append({
                "image_id": image_id,
                "category_id": label,
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "score": round(score, 4),
            })

    # Save COCO-results JSON
    results_path = OUTPUT_DIR / "coco_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f)

    # Evaluate with COCO API
    coco_gt = COCO(str(VAL_ANN))
    coco_dt = coco_gt.loadRes(str(results_path))
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    print("\n=== COCO mAP Results ===")
    print(f"mAP @0.5:0.95: {coco_eval.stats[0]:.4f}")
    print(f"mAP @0.5:     {coco_eval.stats[1]:.4f}")
    print(f"mAP @0.75:    {coco_eval.stats[2]:.4f}")

    return (coco_eval, all_results, coco_gt, coco_dt, coco_eval)


if __name__ == "__main__":
    app.run()
