"""Compile the C kernels. The rest of the configuration is in pyproject.toml."""
import os

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "tn_seq_label._ckernels",
            sources=[
                "src/tn_seq_label/_c/module.c",
                "src/tn_seq_label/_c/forward_backward.c",
                "src/tn_seq_label/_c/viterbi.c",
            ],
            depends=["src/tn_seq_label/_c/kernels.h"],
            extra_compile_args=[] if os.name == "nt" else ["-O3", "-std=c11"],
            # Without a C compiler the package is installed with Python only
            optional=True,
        )
    ]
)
