import os
import logging
from typing import Optional
from segdan.metrics.ccmetrics import CC_METRICS_REGISTRY, CCMetricsTracker
from segdan.metrics.monaimetrics import MONAI_METRICS_REGISTRY, MonaiMetricsTracker
import pytorch_lightning as pl
import segmentation_models_pytorch as smp
import torch
from torch.optim import lr_scheduler
import time
import numpy as np
import pandas as pd
import re

from segdan.metrics.compute_metrics import compute_metrics
from segdan.models.semanticsegmentationmodel import SemanticSegmentationModel
from pytorch_lightning.callbacks import ModelCheckpoint

logger = logging.getLogger(__name__)

class SMPModel(pl.LightningModule, SemanticSegmentationModel):
    def __init__(self, in_channels: int , classes: int, metrics: np.ndarray, imgsz:int, selection_metric: str, epochs:int, t_max: Optional[int], output_path:str, 
                 model_name: str="unet", encoder_name: str="resnet34", fraction:Optional[float]=0.6, val_fold:Optional[int]=0, batch_size: Optional[int]=1, calculate_metrics_every_n_epochs: int=1, **kwargs):
        
        super().__init__()

        SemanticSegmentationModel.__init__(self, classes=classes, epochs=epochs, imgsz=imgsz, metrics=metrics, 
                                           selection_metric=selection_metric, 
                                           model_name=model_name, model_size=encoder_name, output_path=output_path, fraction=fraction, val_fold=val_fold)
        self.model_name = model_name.replace("-", "")
        self.in_channels = in_channels

        self.model = smp.create_model(
            arch=self.model_name,
            encoder_name=self.model_size,
            in_channels=self.in_channels,
            classes=self.out_classes,
            **kwargs,
        )

        self.t_max = t_max
        
        # Preprocessing parameters for image normalization
        params = smp.encoders.get_preprocessing_params(self.model_size)
        self.number_of_classes = self.out_classes
        self.binary = self.out_classes == 1
        self.register_buffer("std", torch.tensor(params["std"]).view(1, 3, 1, 1))
        self.register_buffer("mean", torch.tensor(params["mean"]).view(1, 3, 1, 1))
        self.batch = batch_size
        self.val_fold = val_fold

        self.trackers = []

        for metric in self.metrics:
            if metric in CC_METRICS_REGISTRY: 
                self.trackers.append(CCMetricsTracker(self.metrics, 
                                              stages=("valid", "test"), 
                                              cc_reduction="patient", 
                                              aggregate_modes=("patient",), 
                                              worst_score=imgsz, 
                                              every_n_epochs=calculate_metrics_every_n_epochs)) 
            elif metric in MONAI_METRICS_REGISTRY:
                self.trackers.append(MonaiMetricsTracker(self.metrics, 
                                              stages=("valid", "test"), 
                                              worst_score=imgsz, 
                                              every_n_epochs=calculate_metrics_every_n_epochs)) 


        for tracker in self.trackers:
            tracker.check_binary(self.binary)    

        if self.binary:
            self.loss_mode = smp.losses.BINARY_MODE
        else:
            self.loss_mode = smp.losses.MULTICLASS_MODE

        self.loss_fn = smp.losses.DiceLoss(self.loss_mode, from_logits=True, ignore_index=255)

        # Step metrics tracking
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def forward(self, image):
        # Normalize image
        image = (image - self.mean) / self.std
        mask = self.model(image)
        return mask
    
    def validate_segmentation_batch(self, image, mask):
        
        assert image.ndim == 4, f"Expected image ndim=4, got {image.ndim}"
        h, w = image.shape[2:]
        assert h % 32 == 0 and w % 32 == 0, f"Image dimensions must be divisible by 32, got {h}x{w}"

        if self.binary: 
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            assert mask.ndim == 4, f"Expected binary mask ndim=4, got {mask.ndim}"
            assert mask.max() <= 1.0 and mask.min() >= 0.0, "Binary mask values must be in range [0, 1]"
        else:
            assert mask.ndim == 3, f"Expected multiclass mask ndim=3, got {mask.ndim}"
            mask = mask.long()
        
        return image, mask

    def shared_step(self, batch, stage):
        image, mask = batch

        image, mask = self.validate_segmentation_batch(image, mask)
        
        logits_mask = self.forward(image)

        logits_mask = logits_mask.contiguous()

        loss = self.loss_fn(logits_mask, mask)

        if self.binary:
            prob_mask = logits_mask.sigmoid()
            pred_mask = (prob_mask > 0.5).float()
        
        else:
            prob_mask = logits_mask.softmax(dim=1)
            pred_mask = prob_mask.argmax(dim=1)

        for tracker in self.trackers:
            if tracker.is_active(stage, self.current_epoch):
                tracker.update(pred_mask, mask, stage)

        if self.binary:
            metric_args = {"mode": "binary"}
        else:
            metric_args = {"mode": "multiclass", "num_classes": self.number_of_classes}
            metric_args["ignore_index"] = 255

        tp, fp, fn, tn = smp.metrics.get_stats(pred_mask.long(), mask.long(), **metric_args)
                
        return {
            "loss": loss,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def shared_epoch_end(self, outputs, stage):
        results = compute_metrics(outputs, self.metrics, self.classes, stage, self.trackers)

        self.log_dict(results, prog_bar=True)

    def training_step(self, batch):
        train_loss_info = self.shared_step(batch, "train")
        self.training_step_outputs.append(train_loss_info)
        return train_loss_info

    def on_train_epoch_end(self):
        self.shared_epoch_end(self.training_step_outputs, "train")
        self.training_step_outputs.clear()

    def validation_step(self, batch):
        valid_loss_info = self.shared_step(batch, "valid")
        self.validation_step_outputs.append(valid_loss_info)
        return valid_loss_info

    def on_validation_epoch_start(self):
        for tracker in self.trackers:
            tracker.reset("valid")

    def on_validation_epoch_end(self):
        self.shared_epoch_end(self.validation_step_outputs, "valid")
        self.validation_step_outputs.clear()

    def test_step(self, batch):
        test_loss_info = self.shared_step(batch, "test")
        self.test_step_outputs.append(test_loss_info)
        return test_loss_info

    def on_test_epoch_start(self):
        for tracker in self.trackers:
            tracker.reset("test")

    def on_test_epoch_end(self):
        self.shared_epoch_end(self.test_step_outputs, "test")
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.t_max, eta_min=1e-5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def get_selection_metric_key(self, stage: str) -> str:
        metric = self.selection_metric.lower()

        match = re.fullmatch(r"(.+?)(_class_.+)", metric)

        if match:
            return f"{match.group(1)}_{stage}{match.group(2)}"

        return f"{metric}_{stage}"

    def save_metrics(
        self,
        trainer,
        dataloader,
        experiment_name,
        filename,
        training_time=None,
        checkpoint_path=None,
    ):
        metrics = trainer.test(
            model=self,
            dataloaders=dataloader,
            ckpt_path=checkpoint_path,
            verbose=True,
        )

        if not metrics:
            logger.warning("No metrics to save.")
            return None

        metrics_dict = metrics[0]

        df = pd.DataFrame([metrics_dict])
        df.insert(0, "Experiment", experiment_name)

        if training_time is not None:
            df["Training Time (min)"] = round(training_time / 60.0, 2)

        file_output_path = os.path.join(self.output_path, filename)

        if os.path.exists(file_output_path):
            df_existing = pd.read_csv(file_output_path, sep=";")
            df_combined = pd.concat(
                [df_existing, df],
                ignore_index=True,
            )
        else:
            df_combined = df

        df_combined.to_csv(
            file_output_path,
            sep=";",
            decimal=",",
            index=False,
        )

        self.show_metrics(metrics_dict, "Test")

        logger.info("Test metrics saved in: %s", file_output_path)

        metric_key = self.get_selection_metric_key("test")
        evaluation_metric = metrics_dict.get(metric_key)

        if evaluation_metric is None:
            raise KeyError(
                f"Selection metric '{metric_key}' not found in test metrics. "
                f"Available metrics: {list(metrics_dict.keys())}"
            )

        if torch.is_tensor(evaluation_metric):
            evaluation_metric = evaluation_metric.item()

        return float(evaluation_metric)
    
    def init_trainer(self, train_loader, valid_loader, test_loader):
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.test_loader = test_loader 

    def run_training(self):

        if self.valid_loader is None:
            raise ValueError("Validation DataLoader is required.")

        metric_valid = self.get_selection_metric_key("valid")

        checkpoint_dir = os.path.join(
            self.output_path,
            "lightning_checkpoints",
            f"{self.model_name}-{self.model_size}",
            f"fold-{self.val_fold}",
        )
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="epoch={epoch:02d}-step={step}",
            auto_insert_metric_name=False,
            monitor=metric_valid,
            mode="max",
            save_top_k=1,
            save_last=True,
            verbose=True,
        )

        trainer = pl.Trainer(
            max_epochs=self.epochs,
            log_every_n_steps=1,
            callbacks=[checkpoint_callback],
        )

        start_time = time.time()

        trainer.fit(
            self,
            train_dataloaders=self.train_loader,
            val_dataloaders=self.valid_loader,
        )

        total_time = time.time() - start_time

        best_checkpoint_path = checkpoint_callback.best_model_path
        best_score = checkpoint_callback.best_model_score

        if not best_checkpoint_path or best_score is None:
            raise RuntimeError(
                f"No best checkpoint found for {self.model_name}. "
                f"Monitor: {metric_valid}. "
                f"Available metrics: {list(trainer.callback_metrics.keys())}"
            )

        valid_metric_value = float(best_score.detach().cpu())

        checkpoint = torch.load(
            best_checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        self.load_state_dict(checkpoint["state_dict"])

        model_output_path = self.save_model(
            self.output_path,
            weights_only=True,
        )

        logger.info(
            "Candidate: %s | Validation %s: %.5f",
            self.model_name,
            metric_valid,
            valid_metric_value,
        )

        logger.info("Best checkpoint: %s", best_checkpoint_path)
        logger.info("Model weights: %s", model_output_path)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return (
            valid_metric_value,
            model_output_path,
            best_checkpoint_path,
        )

    def evaluate_test(self):

        logger.info("=" * 60)
        logger.info("FINAL TEST EVALUATION")
        logger.info("Model: %s - %s", self.model_name, self.model_size)
        logger.info("=" * 60)

        trainer = pl.Trainer(
            logger=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        )

        metrics = trainer.test(
            model=self,
            dataloaders=self.test_loader,
            verbose=True,
        )

        if not metrics:
            raise RuntimeError("No test metrics returned.")

        metrics_dict = metrics[0]

        self.show_metrics(metrics_dict, "Final Test")

        filename = os.path.join(
            self.output_path,
            f"final_test_{self.model_name}.csv",
        )

        pd.DataFrame([metrics_dict]).to_csv(
            filename,
            sep=";",
            decimal=",",
            index=False,
        )

        logger.info("Final test metrics saved: %s", filename)

        return metrics_dict