import os
import logging
import pandas as pd
import shutil
from typing import Optional 
import numpy as np
from torch.utils.data import DataLoader

from segdan.utils.constants import SegmentationType
from segdan.models.smpmodel import SMPModel
from segdan.models.hfstransformermodel import HFTransformerModel
from segdan.models.yolomodel import YOLOModel

from segdan.datasets.hfdataset import HFDataset
from segdan.datasets.smpdataset import SMPDataset

from segdan.utils.confighandler import ConfigHandler
from segdan.utils.utils import Utils
from segdan.datasets.augments import get_training_augmentation, get_validation_augmentation



logger = logging.getLogger(__name__)

smp_models_lower = [name.lower() for name in ConfigHandler.SEMANTIC_SEGMENTATION_MODELS["smp"]]
hf_models_lower = [name.lower() for name in ConfigHandler.SEMANTIC_SEGMENTATION_MODELS["hf"]]

def model_training(model_data: dict, general_data:dict, split_path: str, model_output_path: str, hold_out: bool, classes: Optional[np.ndarray], mode_height: int, mode_width:int):

    epochs = int(model_data["epochs"])
    evaluation_metrics = model_data["evaluation_metrics"]

    selection_metric = (
        model_data.get("segmentation_selection_metric") or model_data.get("selection_metric") or "map"
    )

    if hasattr(selection_metric, "get"):
        selection_metric = selection_metric.get()

    segmentation_type = model_data["segmentation"]
    models = model_data["models"]
    background = general_data["background"]

    os.makedirs(model_output_path, exist_ok=True)

    imgsz = Utils.calculate_closest_resize(mode_height, mode_width)
    
    if segmentation_type == SegmentationType.SEMANTIC.value:
        models = rename_model_sizes(models)

        return semantic_model_training(epochs=epochs, imgsz=imgsz, evaluation_metrics=evaluation_metrics, selection_metric=selection_metric, models=models, 
                                split_path=split_path, hold_out=hold_out, classes=classes, background=background, output_path=model_output_path)

    if segmentation_type == SegmentationType.INSTANCE.value:

        batch_size = model_data.get("batch_size", general_data.get("batch_size", 8))

        if hasattr(batch_size, "get"):
            batch_size = batch_size.get()

        return instance_model_training(epochs=epochs, imgsz=imgsz, evaluation_metrics=evaluation_metrics, selection_metric=selection_metric, models=models,
                                split_path=split_path, hold_out=hold_out, classes=classes, background=background, output_path=model_output_path, batch_size=batch_size)
    raise ValueError(f"Unsupported segmentation type: {segmentation_type}. Supported types are: {SegmentationType.SEMANTIC.value}, {SegmentationType.INSTANCE.value}")


def rename_model_sizes(models: np.ndarray):
    
    for model in models:
        model_size = model["model_size"]
        model_name = model["model_name"]

        if model_name in smp_models_lower:
            model["model_size"] = ConfigHandler.CONFIGURATION_VALUES["model_sizes_smp"].get(model_size)

        if model_name in hf_models_lower:
            model["model_size"] = ConfigHandler.CONFIGURATION_VALUES["model_sizes_hf"].get(model_size)

    return models

def get_augment(imgsz, split: str="train"):
    if split.lower() == "train":
        return get_training_augmentation(imgsz, imgsz)

    return get_validation_augmentation(imgsz, imgsz)

def build_model(model_name: str, model_size: str, model_type: str, classes, evaluation_metrics, selection_metric, epochs: int, imgsz: int, output_path: str):
    if model_type=="hf":
        model = HFTransformerModel(model_name=model_name, model_size=model_size, classes=classes, metrics=evaluation_metrics,
                                           selection_metric=selection_metric, epochs=epochs, imgsz=imgsz, output_path=output_path)
    elif model_type=="smp":
        model = SMPModel(in_channels=3, classes=classes, metrics=evaluation_metrics, imgsz=imgsz, selection_metric=selection_metric,
                                            epochs=epochs, t_max=None, output_path=output_path, model_name=model_name, encoder_name=model_size)
        
    return model

def build_dataset(model_type:str, split_path: str, batch_size:int, classes, imgsz, background):

    train_path = os.path.join(split_path, "train") if os.path.exists(os.path.join(split_path, "train")) else None
    val_path = os.path.join(split_path, "val") if os.path.exists(os.path.join(split_path, "val")) else None
    test_path = os.path.join(split_path, "test") if os.path.exists(os.path.join(split_path, "test")) else None

    binary = True if len(classes) == 2 else False

    if model_type == 'hf':
        train_ds = HFDataset(os.path.join(train_path, "images"), os.path.join(train_path, "labels"), classes, 
                             augmentation=get_training_augmentation(imgsz, imgsz), background=background, binary=binary) if train_path else None
        val_ds = HFDataset(os.path.join(val_path, "images"), os.path.join(val_path, "labels"), classes, 
                             augmentation=get_validation_augmentation(imgsz, imgsz), background=background, binary=binary) if val_path else None
        test_ds = HFDataset(os.path.join(test_path, "images"), os.path.join(test_path, "labels"), classes, 
                             augmentation=get_validation_augmentation(imgsz, imgsz), background=background, binary=binary) if test_path else None

        return train_ds, val_ds, test_ds

    if model_type == 'smp':
        train_ds = SMPDataset(images_dir=os.path.join(train_path, "images"), masks_dir=os.path.join(train_path, "labels"), classes=classes, 
                             augmentation=get_training_augmentation(imgsz, imgsz), background=background, binary=binary) if train_path else None
        val_ds = SMPDataset(images_dir=os.path.join(val_path, "images"), masks_dir=os.path.join(val_path, "labels"), classes=classes, 
                             augmentation=get_validation_augmentation(imgsz, imgsz), background=background, binary=binary) if val_path else None
        test_ds = SMPDataset(images_dir=os.path.join(test_path, "images"), masks_dir=os.path.join(test_path, "labels"), classes=classes, 
                             augmentation=get_validation_augmentation(imgsz, imgsz), background=background, binary=binary) if test_path else None


        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4) if train_path else None
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4) if val_ds else None
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4) if test_path else None
        return train_loader, val_loader, test_loader

    # TODO: YOLO or other semantic models
    raise ValueError(f"Unsupported model type {model_type}")

def semantic_model_training(
    epochs: int,
    imgsz: int,
    evaluation_metrics: np.ndarray,
    selection_metric: str,
    models: np.ndarray,
    split_path: str,
    hold_out: bool,
    classes: np.ndarray,
    background: Optional[int],
    output_path: str,
):

    best_metric = -float("inf")
    best_candidate = None

    model_results = []

    if hold_out:
        fold_dirs = [split_path]
    else:
        fold_names = sorted([
            f for f in os.listdir(split_path)
            if f.startswith("fold_")
            and os.path.isdir(os.path.join(split_path, f))
        ])

        fold_dirs = [
            os.path.join(split_path, f)
            for f in fold_names
        ]

    if not fold_dirs:
        raise ValueError("No validation folds found.")

    for model_config in models:

        model_name = model_config["model_name"]
        model_size = model_config["model_size"]

        if model_name in hf_models_lower:
            model_type = "hf"
        elif model_name in smp_models_lower:
            model_type = "smp"
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        fold_scores = []
        best_fold_candidate = None

        logger.info("=" * 60)
        logger.info("Training %s - %s", model_name, model_size)
        logger.info("=" * 60)

        for fold_idx, fold_path in enumerate(fold_dirs):

            model = build_model(
                model_name=model_name,
                model_size=model_size,
                model_type=model_type,
                classes=classes,
                evaluation_metrics=evaluation_metrics,
                selection_metric=selection_metric,
                epochs=epochs,
                imgsz=imgsz,
                output_path=output_path,
            )

            model.val_fold = None if hold_out else fold_idx

            model.autobatch_imgsz()
            batch_size = model.batch

            train, val, test = build_dataset(
                model_type=model_type,
                split_path=fold_path,
                batch_size=batch_size,
                classes=classes,
                imgsz=imgsz,
                background=background,
            )

            if model_type == "smp":
                model.t_max = epochs * len(train)

            model.init_trainer(
                train,
                val,
                test if hold_out else None,
            )

            if hold_out:
                logger.info("Training with Hold-Out validation")
            else:
                logger.info(
                    "Training fold %d/%d",
                    fold_idx + 1,
                    len(fold_dirs),
                )

            score, candidate_path, checkpoint_path = (
                model.run_training()
            )

            if score is None or not np.isfinite(score):
                raise ValueError(
                    f"Invalid validation score for "
                    f"{model_name}, fold {fold_idx}: {score}"
                )

            score = float(score)
            fold_scores.append(score)

            logger.info(
                "%s - %s | Fold %d | Validation %s: %.5f",
                model_name,
                model_size,
                fold_idx,
                selection_metric,
                score,
            )

            candidate = {
                "model": model,
                "model_name": model_name,
                "model_size": model_size,
                "model_type": model_type,
                "fold": fold_idx,
                "score": score,
                "model_path": candidate_path,
                "checkpoint_path": checkpoint_path,
            }

            if (
                best_fold_candidate is None
                or score > best_fold_candidate["score"]
            ):

                if best_fold_candidate is not None:
                    Utils.safe_remove(
                        best_fold_candidate["model_path"]
                    )

                best_fold_candidate = candidate

            else:
                Utils.safe_remove(candidate_path)

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))

        model_results.append({
            "model_name": model_name,
            "model_size": model_size,
            "mean": mean_score,
            "std": std_score,
            "fold_scores": fold_scores,
        })

        logger.info(
            "%s - %s | Mean validation %s: %.5f +/- %.5f",
            model_name,
            model_size,
            selection_metric,
            mean_score,
            std_score,
        )

        if mean_score > best_metric:

            if best_candidate is not None:
                Utils.safe_remove(
                    best_candidate["model_path"]
                )

            best_metric = mean_score
            best_candidate = best_fold_candidate

            logger.info(
                "New best configuration: %s - %s",
                model_name,
                model_size,
            )

        else:
            Utils.safe_remove(
                best_fold_candidate["model_path"]
            )

    if best_candidate is None:
        raise RuntimeError("No valid model was selected.")

    logger.info("=" * 70)
    logger.info("FINAL MODEL COMPARISON")
    logger.info("=" * 70)

    sorted_results = sorted(
        model_results,
        key=lambda result: result["mean"],
        reverse=True,
    )

    for result in sorted_results:
        logger.info(
            "%-15s %-20s | %s: %.5f +/- %.5f",
            result["model_name"],
            result["model_size"],
            selection_metric,
            result["mean"],
            result["std"],
        )

    comparison_df = pd.DataFrame(model_results)
    comparison_df = comparison_df.sort_values(by="mean",ascending=False,)
    comparison_path = os.path.join(output_path,"model_comparison.csv",)
    comparison_df.to_csv(comparison_path,sep=";", decimal=",",index=False,
    )

    logger.info("=" * 70)
    logger.info("BEST MODEL CONFIGURATION")
    logger.info("=" * 70)

    logger.info("Architecture: %s",best_candidate["model_name"])

    logger.info("Encoder: %s",best_candidate["model_size"])

    logger.info("Mean validation %s: %.5f",selection_metric,best_metric)

    if not hold_out:
        logger.info(
            "Best individual fold: %d",
            best_candidate["fold"],
        )

    logger.info("Best individual validation score: %.5f",best_candidate["score"],)

    logger.info("Model weights: %s",best_candidate["model_path"],)

    logger.info("Checkpoint: %s",best_candidate["checkpoint_path"],)

    best_model = best_candidate["model"]

    if not hold_out:

        _, _, test = build_dataset(
            model_type=best_candidate["model_type"],
            split_path=split_path,
            batch_size=best_model.batch,
            classes=classes,
            imgsz=imgsz,
            background=background,
        )

        best_model.test_loader = test

    logger.info("=" * 70)
    logger.info("FINAL TEST EVALUATION")
    logger.info("=" * 70)

    best_model.evaluate_test()

    return best_candidate["model_path"]

def instance_model_training(
    epochs: int,
    imgsz: int,
    evaluation_metrics: np.ndarray,
    selection_metric: str,
    models: np.ndarray,
    split_path: str,
    hold_out: bool,
    classes: np.ndarray,
    background: Optional[int],
    output_path: str,
    batch_size: int,
):

    if not hold_out:
        raise NotImplementedError(
            "Cross-validation is not implemented for instance segmentation models."
        )

    if isinstance(models, str):
        models = [{"model_name": models, "model_size": "small"}]

    os.makedirs(output_path, exist_ok=True)

    best_metric = -float("inf")
    best_model = None
    best_model_path = None

    validation_rows = []

    for model_config in models:

        model_name = str(model_config["model_name"]).lower()
        model_size = str(
            model_config.get("model_size") or "small"
        ).lower()

        if model_name not in {"yolo", "yolo11", "yolo11-seg"}:
            raise ValueError(f"Model {model_name} not implemented yet")

        model = YOLOModel(
            classes=classes,
            epochs=epochs,
            imgsz=imgsz,
            metrics=evaluation_metrics,
            selection_metric=selection_metric,
            output_path=output_path,
            model_name=model_name,
            model_size=model_size,
            batch_size=batch_size,
        )

        run_name = f"yolo11-{model.model_size}-seg"

        logger.info("=" * 60)
        logger.info("Training %s -> Hold out", model.weights_name)
        logger.info("=" * 60)

        score, candidate_path = model.run_training(
            split_path=split_path,
            run_name=run_name,
            test_root=split_path,
        )

        if score is None or not np.isfinite(score):
            raise ValueError(
                f"Invalid validation score for {model.weights_name}: {score}"
            )

        score = float(score)

        validation_rows.append({
            "model": model.weights_name,
            "selection_metric": selection_metric,
            "validation_score": score,
            **{
                f"{key}_val": value
                for key, value in model.validation_metrics.items()
            },
            "training_time": model.training_time,
            "checkpoint_path": str(candidate_path),
        })

        logger.info(
            "%s | Validation %s: %.5f",
            model.weights_name,
            selection_metric,
            score,
        )

        logger.info("Candidate weights: %s", candidate_path)

        # Compare candidates using validation only.
        if score > best_metric:

            best_metric = score
            best_model = model
            best_model_path = candidate_path

            logger.info(
                "New best model: %s | %s: %.5f",
                model.weights_name,
                selection_metric,
                score,
            )

    if best_model is None:
        raise RuntimeError("No valid YOLO model was selected.")

    comparison_df = pd.DataFrame(validation_rows)

    comparison_df = comparison_df.sort_values(
        by="validation_score",
        ascending=False,
    )

    comparison_path = os.path.join(
        output_path,
        "yolo_validation_metrics.csv",
    )

    comparison_df.to_csv(
        comparison_path,
        sep=";",
        decimal=",",
        index=False,
    )

    logger.info("=" * 70)
    logger.info("FINAL MODEL COMPARISON")
    logger.info("=" * 70)

    for _, row in comparison_df.iterrows():
        logger.info(
            "%-25s | Validation %s: %.5f",
            row["model"],
            selection_metric,
            row["validation_score"],
        )

    logger.info("=" * 70)
    logger.info("BEST MODEL CONFIGURATION")
    logger.info("=" * 70)

    logger.info("Best model: %s", best_model.weights_name)
    logger.info("Best validation %s: %.5f", selection_metric, best_metric)
    logger.info("Best model weights: %s", best_model_path)
    logger.info("Validation comparison saved: %s", comparison_path)

    logger.info("=" * 70)
    logger.info("FINAL TEST EVALUATION")
    logger.info("=" * 70)

    test_metrics = best_model.evaluate(split="test")

    for metric_name, value in test_metrics.items():
        logger.info("%-20s: %.5f", metric_name, value)

    test_row = {
        "model": best_model.weights_name,
        "selection_metric": selection_metric,
        "validation_score": best_metric,
        "checkpoint_path": str(best_model_path),
        **{
            f"{key}_test": value
            for key, value in test_metrics.items()
        },
    }

    test_metrics_path = os.path.join(
        output_path,
        "yolo_test_metrics.csv",
    )

    pd.DataFrame([test_row]).to_csv(
        test_metrics_path,
        sep=";",
        decimal=",",
        index=False,
    )

    logger.info("Final test metrics saved: %s", test_metrics_path)
    logger.info("Final model weights: %s", best_model_path)
    logger.info("=" * 70)

    return best_model_path