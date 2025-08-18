"""
Zero-shot defect classification using CLIP
"""

import clip
import torch
from PIL import Image
from pathlib import Path
from typing import List, Tuple
from spec import DefectClassificationSpec, BuiltPrompts

def classify_defects(spec: DefectClassificationSpec, test_dir: Path) -> Tuple[List[str], List[str]]:
    """
    Zero-shot defect classification using CLIP.

    Args:
        spec: Pydantic spec containing prompts and model name.
        test_dir: Path to the test dataset root.
                For this task, we expect filenames to indicate the ground-truth label.
                E.g. `hazelnut_print_*.png` indicates an image with the 'print' defect class.
                `hazelnut_good_*.png` indicates an image of the good/normal class.

    Returns:
        y_true: list of ground-truth labels
        y_pred: list of predicted labels
    """
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(spec.model_name, device=device)
    model.eval()

    # Build prompts and tokenize
    built_prompts = spec.build_prompts()
    text_tokens = clip.tokenize(built_prompts.flat).to(device)

    # Compute text features
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    # Average text features per class
    class_features = []
    start_idx = 0
    for cls in spec.class_names:
        num_prompts = len(built_prompts.per_class[cls])
        cls_features = text_features[start_idx:start_idx+num_prompts]
        cls_avg = cls_features.mean(dim=0)
        cls_avg /= cls_avg.norm()
        class_features.append(cls_avg)
        start_idx += num_prompts

    text_features_avg = torch.stack(class_features)

    # Process test images
    y_true = []
    y_pred = []
    logit_scale = model.logit_scale.exp()

    for img_path in test_dir.glob("*.png"):
        # Extract true label from filename (format: object_label_*.png)
        stem = img_path.stem
        try:
            label_str = stem.split('_')[1]
            true_label = 'normal' if label_str == 'good' else label_str
            if true_label not in spec.class_names:
                continue
        except IndexError:
            continue

        # Preprocess image and get features
        image = Image.open(img_path).convert("RGB")
        img_tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(img_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            # Calculate similarity
            logits = logit_scale * image_features @ text_features_avg.t()
            pred_idx = logits.argmax().item()

        y_true.append(true_label)
        y_pred.append(spec.class_names[pred_idx])

    return y_true, y_pred


