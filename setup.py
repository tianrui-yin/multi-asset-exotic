from setuptools import setup, find_packages

setup(
    name="multi_asset_exotic",
    version="0.1.0",
    description="Multi-asset exotic option pricing and correlation modeling",
    author="Tianrui YIN",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "pandas>=2.0",
        "matplotlib>=3.7",
    ],
)
