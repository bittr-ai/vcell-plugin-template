"""
vcell-plugin-example: Example plugin template for vcell-core.

This package demonstrates how to implement:
- A custom Predictor following the vcell-core Predictor protocol
- A custom Dataset adapter following the PerturbationDataset protocol

Use this as a starting point for your own vcell-core plugins.
"""

from vcell_plugin_example.predictor import MyLinearPredictor
from vcell_plugin_example.dataset import MyDatasetAdapter

__version__ = "0.1.0"
__all__ = ["MyLinearPredictor", "MyDatasetAdapter", "__version__"]
