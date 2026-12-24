"""Component registries: config name -> "module:attr", imported only when the component is built.

Lazy on purpose: `import facemeasure` must not load heavy model runtimes until a component that needs
them is built.
"""
import functools
import inspect
from importlib import import_module

from .config import ComponentConfig

DETECTORS = {
    "yunet": "facemeasure.detectors.yunet:YuNetDetector",
}

LANDMARK_MODELS = {
    "facemesh": "facemeasure.landmarks.facemesh:FaceMeshModel",
}

TARGET_SELECTORS = {
    "largest_face": "facemeasure.selectors:largest_face",
}


def resolve(registry: dict[str, str], name: str):
    """Import and return the class or function registered under `name`."""
    if name not in registry:
        raise KeyError(f"unknown component {name!r}; available: {sorted(registry)}")
    module, _, attr = registry[name].partition(":")
    return getattr(import_module(module), attr)


def build(registry: dict[str, str], spec: ComponentConfig):
    return resolve(registry, spec.name)(**spec.params)


def build_detector(spec: ComponentConfig):
    return build(DETECTORS, spec)


def build_landmark_model(spec: ComponentConfig):
    return build(LANDMARK_MODELS, spec)


def build_selector(spec: ComponentConfig):
    """Selectors are functions: bind `spec.params` to them instead of calling with them."""
    fn = resolve(TARGET_SELECTORS, spec.name)
    inspect.signature(fn).bind_partial(**spec.params)  # unknown params fail here, not on the first image
    return functools.partial(fn, **spec.params)
