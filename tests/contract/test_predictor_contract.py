"""
Contract tests for MyLinearPredictor.

These tests verify that the predictor implementation conforms to the
vcell-core Predictor protocol. They cover:

1. Protocol compliance (structural typing)
2. State transitions (is_fitted)
3. Required properties (model_id, supported_output_types)
4. Prediction output validation (PredictionResult structure)
5. Uncertainty requirements (never None)
6. Gene validation (reject unknown genes)
7. Batch ordering (predict_batch preserves order)

Run with: pytest tests/contract/test_predictor_contract.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from vcell.contracts import (
    FittablePredictor,
    OutputType,
    PerturbationSpec,
    PerturbationType,
    UncertaintyMethod,
)

from vcell_plugin_example import MyLinearPredictor


class TestPredictorProtocolCompliance:
    """Verify structural typing compliance with FittablePredictor protocol."""

    def test_implements_fittable_predictor_protocol(self, my_predictor):
        """Predictor must be recognized as FittablePredictor via structural typing."""
        assert isinstance(my_predictor, FittablePredictor)

    def test_model_id_format(self, my_predictor):
        """model_id should follow 'namespace/name' convention."""
        assert "/" in my_predictor.model_id
        assert len(my_predictor.model_id.split("/")) == 2

    def test_model_version_is_string(self, my_predictor):
        """model_version should be a non-empty string."""
        assert isinstance(my_predictor.model_version, str)
        assert len(my_predictor.model_version) > 0

    def test_supports_pseudobulk(self, my_predictor):
        """Must support PSEUDOBULK output for VCC compatibility."""
        assert OutputType.PSEUDOBULK in my_predictor.supported_output_types

    def test_supported_perturbation_types_not_empty(self, my_predictor):
        """Should support at least one perturbation type."""
        assert len(my_predictor.supported_perturbation_types) > 0


class TestFittablePredictor:
    """Test FittablePredictor extension requirements."""

    def test_is_fitted_false_initially(self, my_predictor):
        """is_fitted should be False before fit() is called."""
        assert not my_predictor.is_fitted

    def test_is_fitted_true_after_fit(self, my_predictor_fitted):
        """is_fitted should be True after fit() is called."""
        assert my_predictor_fitted.is_fitted

    def test_predict_before_fit_raises(self, my_predictor):
        """Calling predict() before fit() should raise RuntimeError."""
        spec = PerturbationSpec(
            target_genes=["G000"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        with pytest.raises(RuntimeError, match="not fitted"):
            my_predictor.predict(None, spec, ["G000", "G001"])

    def test_fit_validates_perturbation_key(self, adata_small_contract):
        """fit() should raise ValueError for missing perturbation_key."""
        predictor = MyLinearPredictor()
        with pytest.raises(ValueError, match="not in"):
            predictor.fit(adata_small_contract, perturbation_key="nonexistent_column")

    def test_fit_validates_control_cells_exist(self, adata_small_contract):
        """fit() should raise ValueError if no control cells found."""
        predictor = MyLinearPredictor()
        with pytest.raises(ValueError, match="No cells"):
            predictor.fit(
                adata_small_contract,
                control_key="nonexistent_control",
                perturbation_key="target_gene",
            )


class TestPredictionResult:
    """Test PredictionResult structure and validation."""

    def test_predict_returns_valid_result(self, my_predictor_fitted, adata_small_contract):
        """predict() should return valid PredictionResult."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        # Verify required fields
        assert result.perturbation == spec
        assert result.predicted_expression.shape == (len(gene_set),)
        assert result.gene_names == gene_set
        assert result.output_type == OutputType.PSEUDOBULK
        assert result.model_id == my_predictor_fitted.model_id
        assert result.model_version == my_predictor_fitted.model_version

    def test_prediction_expression_dtype(self, my_predictor_fitted, adata_small_contract):
        """predicted_expression should be float32."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert result.predicted_expression.dtype == np.float32

    def test_inference_config_present(self, my_predictor_fitted, adata_small_contract):
        """PredictionResult should include typed InferenceConfig."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set, seed=42)

        assert result.inference_config is not None
        assert result.inference_config.seed == 42


class TestUncertainty:
    """Test uncertainty estimation requirements."""

    def test_uncertainty_is_never_none(self, my_predictor_fitted, adata_small_contract):
        """Every prediction MUST include uncertainty (protocol requirement)."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert result.uncertainty is not None

    def test_uncertainty_shape_matches_genes(self, my_predictor_fitted, adata_small_contract):
        """uncertainty.n_genes must match prediction gene count."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert result.uncertainty.n_genes == len(gene_set)
        assert result.uncertainty.std.shape == (len(gene_set),)

    def test_uncertainty_method_is_valid(self, my_predictor_fitted, adata_small_contract):
        """Uncertainty method should be a valid enum value."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert result.uncertainty.method in UncertaintyMethod

    def test_uncertainty_std_no_nan(self, my_predictor_fitted, adata_small_contract):
        """uncertainty.std should not contain NaN values."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert not np.any(np.isnan(result.uncertainty.std))


class TestGeneValidation:
    """Test gene set validation."""

    def test_rejects_unknown_genes(self, my_predictor_fitted, adata_small_contract):
        """Should raise ValueError for genes not in training data."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()

        with pytest.raises(ValueError, match="not in training"):
            my_predictor_fitted.predict(controls, spec, ["NONEXISTENT_GENE"])

    def test_accepts_subset_of_training_genes(self, my_predictor_fitted, adata_small_contract):
        """Should accept any subset of training genes."""
        spec = PerturbationSpec(
            target_genes=["TP53"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()

        # Use first 5 genes only
        gene_set = list(adata_small_contract.var_names)[:5]

        result = my_predictor_fitted.predict(controls, spec, gene_set)
        assert result.gene_names == gene_set


class TestBatchPrediction:
    """Test batch prediction behavior."""

    def test_predict_batch_preserves_order(self, my_predictor_fitted, adata_small_contract):
        """predict_batch() results should match input order."""
        specs = [
            PerturbationSpec(target_genes=["TP53"], perturbation_type=PerturbationType.CRISPR_I),
            PerturbationSpec(target_genes=["CHMP3"], perturbation_type=PerturbationType.CRISPR_I),
        ]
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        results = my_predictor_fitted.predict_batch(controls, specs, gene_set)

        assert len(results) == len(specs)
        for result, spec in zip(results, specs):
            assert result.perturbation.perturbation_id == spec.perturbation_id

    def test_predict_batch_empty_list(self, my_predictor_fitted, adata_small_contract):
        """predict_batch() with empty list should return empty list."""
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        results = my_predictor_fitted.predict_batch(controls, [], gene_set)

        assert results == []


class TestUnseenPerturbations:
    """Test handling of unseen perturbations."""

    def test_unseen_perturbation_uses_global_effect(
        self, my_predictor_fitted, adata_small_contract
    ):
        """Unseen perturbations should use global mean effect (not fail)."""
        spec = PerturbationSpec(
            target_genes=["UNSEEN_GENE"],
            perturbation_type=PerturbationType.CRISPR_I,
        )
        controls = adata_small_contract[
            adata_small_contract.obs["target_gene"] == "non-targeting"
        ].copy()
        gene_set = list(adata_small_contract.var_names)[:10]

        # Should not raise - uses global mean effect
        result = my_predictor_fitted.predict(controls, spec, gene_set)

        assert result.perturbation == spec
        assert result.predicted_expression.shape == (len(gene_set),)
