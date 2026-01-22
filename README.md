# vcell-plugin-template

A GitHub template repository for creating vcell-core plugins.

This template demonstrates how to implement:
- **Custom Predictors** following the vcell-core `Predictor` protocol
- **Custom Dataset Adapters** following the `PerturbationDataset` protocol
- **Contract tests** to verify protocol compliance

## Quick Start

### Use This Template

1. Click "Use this template" on GitHub, or clone directly:
   ```bash
   git clone https://github.com/bittr-ai/vcell-plugin-template my-vcell-plugin
   cd my-vcell-plugin
   ```

2. Rename the package:
   ```bash
   # Rename directory
   mv src/vcell_plugin_example src/my_plugin_name

   # Update pyproject.toml with your package name
   # Update __init__.py imports
   ```

3. Install in development mode:
   ```bash
   pip install -e ".[dev]"
   ```

4. Run contract tests:
   ```bash
   pytest tests/contract/ -v
   ```

## What's Included

```
vcell-plugin-template/
├── src/vcell_plugin_example/
│   ├── __init__.py           # Package exports
│   ├── predictor.py          # Example Predictor implementation
│   └── dataset.py            # Example Dataset adapter implementation
├── tests/
│   ├── conftest.py           # Fixtures using vcell-core's factory
│   └── contract/
│       ├── test_predictor_contract.py   # Predictor protocol tests
│       └── test_dataset_contract.py     # Dataset protocol tests
├── pyproject.toml            # Package configuration with entry points
└── README.md                 # This file
```

## Implementing a Custom Predictor

The example predictor in `src/vcell_plugin_example/predictor.py` demonstrates:

```python
from dataclasses import dataclass
from vcell.contracts import (
    PredictionResult, PerturbationSpec, UncertaintyEstimate,
    OutputType, UncertaintyMethod, GeneReference, InferenceConfig
)

@dataclass
class MyPredictor:
    """Custom predictor using structural typing (no inheritance needed)."""

    model_id: str = "my-org/my-predictor"
    model_version: str = "1.0.0"

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def supported_output_types(self) -> list[OutputType]:
        return [OutputType.PSEUDOBULK]  # Required for VCC

    @property
    def supported_perturbation_types(self) -> list[PerturbationType]:
        return [PerturbationType.CRISPR_I, PerturbationType.CRISPR_KO]

    def fit(self, train_adata, *, control_key="non-targeting", **kwargs):
        # Learn from training data
        self._fitted = True

    def predict(self, control_adata, perturbation, gene_set, **kwargs) -> PredictionResult:
        # Generate prediction with REQUIRED uncertainty
        return PredictionResult(
            perturbation=perturbation,
            predicted_expression=prediction,
            gene_names=list(gene_set),
            output_type=OutputType.PSEUDOBULK,
            uncertainty=UncertaintyEstimate(
                method=UncertaintyMethod.BOOTSTRAP,
                std=std,
                n_samples=100,
            ),
            model_id=self.model_id,
            model_version=self.model_version,
            inference_config=InferenceConfig(seed=seed),
        )
```

### Key Requirements

1. **Uncertainty is REQUIRED**: Every `PredictionResult` must include an `UncertaintyEstimate`
2. **PSEUDOBULK support**: Must be in `supported_output_types` for VCC compatibility
3. **model_id format**: Use "namespace/name" convention (e.g., "my-org/my-predictor")
4. **Gene validation**: Reject genes not in training data

## Implementing a Custom Dataset Adapter

The example adapter in `src/vcell_plugin_example/dataset.py` demonstrates:

```python
@dataclass
class MyDataset:
    """Custom dataset adapter using structural typing."""

    adata: AnnData
    perturbation_key: str = "target_gene"
    control_label: str = "non-targeting"
    batch_key: str | None = "batch"

    @property
    def dataset_id(self) -> str:
        return "my-dataset-v1"

    @property
    def expression_space(self) -> ExpressionSpace:
        return ExpressionSpace.LOG1P  # or RAW

    @property
    def gene_reference(self) -> GeneReference:
        return GeneReference.from_list(self.gene_names)

    def get_control_cells(self, *, batch=None, **kwargs) -> AnnData:
        # Support batch stratification for matched-control methods
        ...

    def iterate_perturbations(self, *, include_controls=False):
        # Memory-efficient iteration
        for pert_id in self.perturbation_ids:
            yield pert_id, self.get_perturbation_cells(pert_id)
```

### Key Requirements

1. **Expression space reporting**: Explicitly report RAW vs LOG1P
2. **Batch stratification**: `get_control_cells()` must support `batch` parameter
3. **Gene reference**: Provide for alignment validation
4. **Memory efficiency**: Use iteration for large datasets

## Running Contract Tests

Contract tests verify your implementation follows the vcell-core protocol:

```bash
# Run all contract tests
pytest tests/contract/ -v

# Run predictor tests only
pytest tests/contract/test_predictor_contract.py -v

# Run dataset tests only
pytest tests/contract/test_dataset_contract.py -v
```

### Test Coverage

The contract tests verify:

**Predictor Protocol:**
- Protocol compliance via structural typing
- State transitions (is_fitted)
- Required properties (model_id, supported_output_types)
- Prediction output structure
- Uncertainty requirements (never None)
- Gene validation
- Batch ordering preservation

**Dataset Protocol:**
- Protocol compliance
- Required properties
- Control cell access with batch stratification
- Expression space reporting
- Gene reference alignment
- Pseudobulk aggregation

## Entry Points for Plugin Discovery

The `pyproject.toml` includes entry points so vcell-core can discover your implementations:

```toml
[project.entry-points."vcell.predictors"]
my_predictor = "my_plugin:MyPredictor"

[project.entry-points."vcell.datasets"]
my_dataset = "my_plugin:MyDataset"
```

## vcell-core Dependency

This template depends on vcell-core for:
- Contract types (`PredictionResult`, `UncertaintyEstimate`, etc.)
- Protocols (`Predictor`, `PerturbationDataset`)
- Test fixtures (`make_synthetic_adata`)

```toml
dependencies = [
    "vcell-core>=0.1.0",
]
```

## Contract Evolution Policy

vcell-core follows **additive-only changes** during v0.x:

- New optional fields may be added to contracts
- New optional methods may be added to protocols
- Existing fields and methods will not change semantics
- Breaking changes require major version bump (v1.0)

Your plugin should:
- Pass contract tests against the vcell-core version you depend on
- Avoid relying on internal/private APIs
- Re-run contract tests when upgrading vcell-core

## Resources

- [vcell-core Documentation](https://github.com/bittr-ai/vcell-core/docs)
- [Implementing a Predictor](https://github.com/bittr-ai/vcell-core/docs/implementing_predictor.md)
- [Implementing a Dataset Adapter](https://github.com/bittr-ai/vcell-core/docs/implementing_dataset.md)
- [Contract Specification](https://github.com/bittr-ai/vcell-core/working_docs/specs/02_contracts.md)

## License

Apache 2.0
