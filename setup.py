from setuptools import setup, find_packages

setup(
    name="nestynet",
    version="0.1.0",
    description="A package for fitting functions, solving PDEs, Hamiltonian dynamics, optimization and much more",
    author="Rodrigo Ibata",
    author_email="rodrigo.ibata@astro.unistra.fr",
    packages=find_packages(),  # This finds all packages (directories containing __init__.py)
    install_requires=[
        # List of package dependencies here,
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
