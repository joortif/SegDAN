import os
from typing import Any, Callable, Optional
import torch
import logging

from transformers import OneFormerProcessor

from segdan.exceptions.exceptions import NoValidAutobatchConfigException
import segdan.utils.constants
import segmentation_models_pytorch as smp

logger = logging.getLogger(__name__)

def _extract_first_tensor(obj):
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            t = _extract_first_tensor(v)
            if t is not None:
                return t
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = _extract_first_tensor(v)
            if t is not None:
                return t
    for attr in ["logits", "out", "preds", "class_queries_logits", "masks_queries_logits", "last_hidden_state"]:
        if hasattr(obj, attr):
            v = getattr(obj, attr)
            if torch.is_tensor(v) or (isinstance(v, (list, tuple, dict)) and _extract_first_tensor(v) is not None):
                return _extract_first_tensor(v)
    return None

def _tensorlist_to_hwc_numpy_list(tensor: torch.Tensor):
    # tensor: (B, C, H, W) o (C, H, W)
    if tensor.dim() == 4:
        # Batch
        return [img.permute(1, 2, 0).cpu().numpy() for img in tensor]
    elif tensor.dim() == 3:
        # Single image
        return [tensor.permute(1, 2, 0).cpu().numpy()]
    else:
        raise ValueError("3D or 4D tensor expected")

def calculate_model_size(model: torch.nn.Module):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    total_size_bytes = param_size + buffer_size
    total_size_gb = total_size_bytes / (1024 ** 3)  
    return total_size_gb
    


def profile_memory(
    img: Any,
    model: torch.nn.Module,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = smp.losses.DiceLoss,
    device: Optional[torch.device] = None,
    processor=None,
    verbose: bool = False
) -> float:
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )

    gb = 1 << 30
    is_cuda = device.type == "cuda"

    model.to(device)
    model.train()

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.zero_grad(set_to_none=True)

    outputs = None
    proc_out = None
    loss = None
    try:

        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "profile_memory() cannot run inside torch.inference_mode(). "
                "Please disable inference mode before profiling."
            )

        with torch.enable_grad():
            inputs_for_processor = img
            if processor is not None:

                args = {
                    "images": inputs_for_processor,
                    "do_resize": False,
                    "do_normalize": True,
                    "do_rescale": False,
                    "return_tensors": "pt",
                }

                if isinstance(processor, OneFormerProcessor):

                    if torch.is_tensor(img):
                        bs = img.shape[0]
                    else:
                        bs = len(img)

                    args["task_inputs"] = ["semantic"] * bs
                    processor.image_processor.num_text = 1

                if torch.is_tensor(inputs_for_processor):
                    images_list = _tensorlist_to_hwc_numpy_list(
                        inputs_for_processor
                    )
                    args["images"] = images_list

                proc_out = processor(**args)

            if proc_out is not None:

                img_device = {}

                for k, v in proc_out.items():

                    if torch.is_tensor(v):
                        img_device[k] = v.to(device)

                    elif isinstance(v, (list, tuple)):

                        new_list = [
                            elem.to(device) if torch.is_tensor(elem)
                            else elem
                            for elem in v
                        ]

                        img_device[k] = new_list

                    else:
                        img_device[k] = v
                outputs = model(**img_device)

            else:
                model_input = (
                    img.to(device) if torch.is_tensor(img)
                    else img
                )

                outputs = model(model_input)

    except Exception as e:

        if verbose:

            try:
                batch_size = (
                    img.shape[0] if torch.is_tensor(img)
                    else len(img)
                )
            except Exception:
                batch_size = "unknown"

            if "out of memory" in str(e).lower():

                print(
                    f"CUDA out of memory during forward pass "
                    f"(batch_size={batch_size})."
                )

            else:

                print(
                    f"Forward pass failed "
                    f"({type(e).__name__}): {e}"
                )

        raise

    if outputs is None:
        raise RuntimeError(
            "The model forward pass completed without producing outputs."
        )
    try:

        with torch.enable_grad():

            model_loss = getattr(outputs, "loss", None)

            if model_loss is None and isinstance(outputs, dict):
                model_loss = outputs.get("loss")

            if model_loss is not None:

                loss = model_loss

                if verbose:
                    print("Using loss returned by the model.")

            else:

                # SMP and standard segmentation models
                first_tensor = _extract_first_tensor(outputs)

                if first_tensor is None or not torch.is_tensor(first_tensor):

                    raise RuntimeError(
                        "No valid tensor was found in the model outputs."
                    )

                if verbose:
                    print(
                        "Using mean of the first output tensor "
                        "as fallback loss."
                    )

                loss = first_tensor.float().mean()

            if not torch.is_tensor(loss):

                raise TypeError(
                    "The computed loss is not a PyTorch tensor."
                )

            if not loss.requires_grad:

                raise RuntimeError(
                    "The loss tensor does not require gradients. "
                    "Check whether model parameters are frozen or "
                    "whether the forward pass is disconnected from "
                    "the autograd graph."
                )

            if verbose:

                print(
                    f"Loss requires_grad: {loss.requires_grad}"
                )

                print(
                    f"Loss grad_fn: {loss.grad_fn}"
                )

            loss.backward()

            if verbose:
                print("Backward pass completed successfully.")

    except Exception as e:

        if verbose:
            print(
                f"Backward or loss computation failed "
                f"({type(e).__name__}): {e}"
            )

        raise
    peak = 0.0
    try:

        if is_cuda:

            torch.cuda.synchronize(device)

            peak = (
                torch.cuda.max_memory_allocated(device) / gb
            )

            if verbose:
                print(
                    f"Peak GPU memory allocated: {peak:.4f} GB"
                )

        else:

            if verbose:
                print(
                    "CUDA memory profiling is unavailable on CPU. "
                    "Returning 0.0 GB."
                )

    finally:

        model.zero_grad(set_to_none=True)

        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    return float(peak)


def autobatch(
    model: torch.nn.Module,
    imgsz=224,
    fraction=0.6
) -> int:
    device = next(model.parameters()).device
        
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    except ValueError as e:
        raise RuntimeError(
            "CUDA operations attempted on CPU. Please run the training on a GPU-enabled environment."
        ) from e
    
    if device.type == 'cuda':
        gb = 1 << 30  # bytes to GiB (1024 ** 3)
        
        d = f"CUDA:{os.getenv('CUDA_VISIBLE_DEVICES', '0').strip()[0]}"  
        properties = torch.cuda.get_device_properties(device)  # device properties
        t = properties.total_memory / gb  # GiB total
        r = torch.cuda.memory_reserved(device) / gb  # GiB reserved
        a = torch.cuda.memory_allocated(device) / gb  # GiB allocated
        f = t - (r + a)  # GiB free
        model_size = calculate_model_size(model)
        usable_mem = f * fraction
        
        if f < 0 or usable_mem < 0:
            raise NoValidAutobatchConfigException(usable_mem)
            
        if model_size > usable_mem:
            raise NoValidAutobatchConfigException(usable_mem, f"Model size ({model_size:.2f} GB) exceeds usable memory ({usable_mem:.2f} GB).")
            
        logger.info(f"{d} device properties (GiB): ")
        logger.info(f"    Total memory: {t:.2f}")
        logger.info(f"    Reserved memory: {r:.2f}")
        logger.info(f"    Allocated memory: {a:.2f}")
        logger.info(f"    Free memory: {f:.2f}")
        logger.info(f"    Model size: {model_size:.2f}")
        logger.info(f"    Usable memory: {usable_mem:.2f}")
    else: 
        usable_mem = None 
        
    batch_sizes = sorted(segdan.utils.constants.AUTOBATCH_SIZES, reverse=True)

    best_batch = None
    for bs in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        imgs = torch.empty(bs, 3, imgsz, imgsz, device=device)
        
        try:
            mem_used = profile_memory(imgs, model, device)
            logger.info(f"Testing batch_size={bs}, mem={mem_used:.2f}GB")
        except Exception as e:
            logger.error(f"  Error profiling batch_size={bs}: {e}")
            continue
            
        if usable_mem and mem_used <= usable_mem:
            best_batch = bs
            break   
        
    if best_batch is None:
        raise NoValidAutobatchConfigException(usable_mem)

    logger.info(f"Best batch size found: {best_batch}")
    return best_batch 