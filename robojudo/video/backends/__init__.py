"""Lazy vision backend registration using RoboJuDo's native registry."""
from robojudo.utils.module_registry import Registry
from .base import VisionBackend, VisionReference as VisionReference

vision_registry = Registry(package=__name__, base_class=VisionBackend)
VISION_BACKENDS = {"tcn": "TcnBackend", "tcn-gru": "TcnGruBackend", "teacher": "TeacherBackend"}
vision_registry.add("TcnBackend", ".tcn")
vision_registry.add("TcnGruBackend", ".tcn")
vision_registry.add("TeacherBackend", ".teacher")


def backend_type(name):
    if name not in VISION_BACKENDS:
        raise ValueError(f"Unsupported vision backend: {name}")
    return vision_registry.get(VISION_BACKENDS[name])


def create_backend(options):
    return backend_type(options.variant)(options)
