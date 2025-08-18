"""
Spec containing the configuration for the defect classification task
"""
from typing import List, Optional, Dict
from pydantic import BaseModel
from dataclasses import dataclass

# A small, sane default set of CLIP-style prompt templates (can be extended downstream).
DEFAULT_PROMPT_TEMPLATES: List[str] = [
    "a photo of {label}.",
    "a close-up photo of {label}.",
    "a cropped photo of {label}.",
    "a bright photo of {label}.",
    "a dark photo of {label}.",
]

@dataclass
class BuiltPrompts:
    """Container returned by DefectClassificationSpec.build_prompts()."""
    per_class: Dict[str, List[str]]  # class_name -> list of prompts
    flat: List[str]                  # flattened list (same order as class_names, but repeated per template)


class DefectClassificationSpec(BaseModel):
    """
    Configuration for defect classification.

    Attributes:
        class_names: Ordered list of class names (e.g., ["normal", "crack", "cut", ...]).
                     The index order defines the logit order at inference time.
        prompts: Optional 1:1 list of prompts aligned to class_names.
                 If omitted, prompts will be auto-generated from templates.
        model_name: CLIP variant to load (e.g., "ViT-B/32", "ViT-L/14@336px").
        object_name: The product/object name to appear in prompts (e.g., "hazelnut").
        prompt_templates: Templates with "{label}" placeholder for auto-building prompts.
        normal_label_texts: Texts used when class == "normal" (each is substituted into {label}).
        defect_label_template: Template to render defect labels into a readable phrase.
                               Example: "a {object} with {defect} defect"
    """
    # TODO: Define attributes here with appropriate types and default values if any.
    class_names: List[str]
    prompts: Optional[List[str]] = None
    model_name: str = "ViT-B/32"

    # Optional quality-of-life fields for auto-building prompts
    object_name: str = "hazelnut"
    prompt_templates: List[str] = DEFAULT_PROMPT_TEMPLATES

    # How to phrase "normal" vs defect labels
    normal_label_texts: List[str] = [
        "normal {object}",
        "undamaged {object}",
        "{object} with no defects",
        "good {object}",
    ]
    defect_label_template: str = "a {object} with {defect} defect"

    def _render_label(self, cls: str) -> List[str]:
        """
        Return one or more readable label strings for a class.
        For 'normal', use normal_label_texts; for defects, use defect_label_template.
        """
        if cls.lower() in {"normal", "good"}:
            return [t.format(object=self.object_name) for t in self.normal_label_texts]
        # treat anything else as a defect name
        return [self.defect_label_template.format(object=self.object_name, defect=cls)]

    def build_prompts(self) -> BuiltPrompts:
        """
        Build prompts for each class.
        If explicit self.prompts exist and match class_names length, use them (1:1).
        Otherwise, generate prompts via templates and label renderings.
        """
        per_class: Dict[str, List[str]] = {}

        if self.prompts is not None:
            if len(self.prompts) != len(self.class_names):
                raise ValueError("Length of `prompts` must match `class_names`.")
            for cls, p in zip(self.class_names, self.prompts):
                per_class[cls] = [p]
        else:
            for cls in self.class_names:
                # one or more readable labels for this class
                labels = self._render_label(cls)
                # expand with templates (ensemble)
                expanded = []
                for lbl in labels:
                    for tmpl in self.prompt_templates:
                        expanded.append(tmpl.format(label=lbl))
                per_class[cls] = expanded

        # Flatten prompts in class order (useful for downstream tokenization in a fixed order)
        flat: List[str] = []
        for cls in self.class_names:
            flat.extend(per_class[cls])

        return BuiltPrompts(per_class=per_class, flat=flat)




