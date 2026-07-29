from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

setup(
    name="alpha_engine",
    ext_modules=[Pybind11Extension("alpha_engine", ["cpp/engine.cpp"])],
    cmdclass={"build_ext": build_ext},
)
