"""Compile the C kernels. The rest of the configuration is in pyproject.toml."""
import os

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "merotag._ckernels",
            sources=[
                "src/merotag/_c/module.c",
                "src/merotag/_c/forward_backward.c",
                "src/merotag/_c/viterbi.c",
            ],
            depends=["src/merotag/_c/kernels.h"],
            extra_compile_args=[] if os.name == "nt" else ["-O3", "-std=c11"],
            # Without a C compiler the package is installed with Python only
            optional=True,
        )
    ]
)
