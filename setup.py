from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="promptppm",
    version="1.0.0",
    description="Prompt Privacy Protection Method Using Differential Privacy for Large Language Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/PromptPPM",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "config": ["pyyaml>=6.0"],
        },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)


