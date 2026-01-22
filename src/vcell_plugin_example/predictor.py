"""
Example Predictor implementation for vcell-core.

This module demonstrates how to implement a custom predictor that:
1. Follows the vcell-core Predictor protocol (structural typing)
2. Includes required uncertainty estimation
3. Implements the FittablePredictor extension
4. Provides full provenance tracking

The predictor does not inherit from any base class - it uses structural typing
via Python's Protocol. This means it can live in any package without importing
vcell-core at runtime (only for type annotations if desired).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from anndata import AnnData

# vcell-core imports for types and protocols
from vcell.contracts import (
    ExpressionSpace,
    GeneReference,
    GeneSet,
    InferenceConfig,
    ModelId,
    ModelVersion,
    OutputType,
    PerturbationSpec,
    PerturbationType,
    PredictionResult,
    UncertaintyEstimate,
    UncertaintyMethod,
)


@dataclass
class MyLinearPredictor:
    """A simple linear perturbation predictor implementing the vcell-core protocol.

    This predictor learns per-perturbation effects from training data and
    applies them to control cells. It implements the FittablePredictor protocol
    from vcell-core using structural typing (no inheritance required).

    The predictor:
    - Learns per-perturbation mean effects during fit()
    - Applies effects to control cells during predict()
    - Computes bootstrap uncertainty for all predictions
    - Tracks full provenance for reproducibility

    Attributes:
        model_id: Unique identifier following "namespace/name" convention.
        model_version: Semantic version for reproducibility tracking.
        n_bootstrap: Number of bootstrap samples for uncertainty estimation.
        seed: Optional random seed for reproducibility.

    Example:
        >>> predictor = MyLinearPredictor()
        >>> predictor.fit(train_adata, control_key="non-targeting")
        >>> result = predictor.predict(controls, perturbation, gene_set)
        >>> print(result.uncertainty.mean_std)
    """

    # Required protocol properties
    model_id: ModelId = "my-org/linear-predictor"
    model_version: ModelVersion = "1.0.0"

    # Configuration
    n_bootstrap: int = 100
    seed: int | None = None

    # Private state (set during fit)
    _fitted: bool = field(default=False, repr=False)
    _gene_names: list[str] | None = field(default=None, repr=False)
    _control_mean: np.ndarray | None = field(default=None, repr=False)
    _perturbation_effects: dict[str, np.ndarray] | None = field(default=None, repr=False)
    _global_mean_effect: np.ndarray | None = field(default=None, repr=False)

    # =========================================================================
    # Protocol Properties (required by Predictor protocol)
    # =========================================================================

    @property
    def is_fitted(self) -> bool:
        """Whether fit() has been called successfully."""
        return self._fitted

    @property
    def supported_perturbation_types(self) -> list[PerturbationType]:
        """Perturbation types this predictor can handle.

        Returns list of PerturbationType enum values. Predictions for
        unsupported types should raise ValueError.
        """
        return [
            PerturbationType.CRISPR_I,
            PerturbationType.CRISPR_KO,
            PerturbationType.CRISPR_A,
        ]

    @property
    def supported_output_types(self) -> list[OutputType]:
        """Output formats this predictor can produce.

        Must include PSEUDOBULK for VCC compatibility.
        """
        return [OutputType.PSEUDOBULK]

    # =========================================================================
    # FittablePredictor Methods
    # =========================================================================

    def fit(
        self,
        train_adata: AnnData,
        *,
        control_key: str = "non-targeting",
        perturbation_key: str = "target_gene",
        **kwargs: Any,
    ) -> None:
        """Fit the predictor on training data.

        Learns per-perturbation effects as (perturbed_mean - control_mean).
        Effects are stored for application during prediction.

        Parameters
        ----------
        train_adata : AnnData
            Training data containing control and perturbed cells.
            - .X: Expression matrix (cells x genes), typically log-normalized
            - .obs[perturbation_key]: Perturbation labels
        control_key : str
            Value in perturbation column identifying control cells.
        perturbation_key : str
            Column in .obs containing perturbation labels.
        **kwargs
            Additional predictor-specific parameters (ignored here).

        Raises
        ------
        ValueError
            If perturbation_key not in obs or no control cells found.
        """
        if perturbation_key not in train_adata.obs:
            raise ValueError(f"'{perturbation_key}' not in train_adata.obs")

        # Store gene order for validation during predict()
        self._gene_names = list(train_adata.var_names)

        # Helper to convert sparse to dense
        def to_dense(x: Any) -> np.ndarray:
            if hasattr(x, "toarray"):
                return x.toarray()
            return np.asarray(x)

        # Compute control mean
        ctrl_mask = train_adata.obs[perturbation_key].astype(str) == control_key
        if not ctrl_mask.any():
            raise ValueError(f"No cells with {perturbation_key}='{control_key}'")

        ctrl_X = to_dense(train_adata[ctrl_mask].X)
        self._control_mean = ctrl_X.mean(axis=0).astype(np.float32)

        # Learn per-perturbation effects
        self._perturbation_effects = {}
        all_perts = set(train_adata.obs[perturbation_key].astype(str))
        all_perts.discard(control_key)

        effects_list = []
        for pert_id in sorted(all_perts):
            pert_mask = train_adata.obs[perturbation_key].astype(str) == pert_id
            pert_X = to_dense(train_adata[pert_mask].X)
            pert_mean = pert_X.mean(axis=0).astype(np.float32)
            effect = pert_mean - self._control_mean
            self._perturbation_effects[pert_id] = effect
            effects_list.append(effect)

        # Global mean effect for unseen perturbations
        if effects_list:
            self._global_mean_effect = np.mean(effects_list, axis=0).astype(np.float32)
        else:
            self._global_mean_effect = np.zeros_like(self._control_mean)

        self._fitted = True

    def predict(
        self,
        control_adata: AnnData,
        perturbation: PerturbationSpec,
        gene_set: GeneSet,
        *,
        n_uncertainty_samples: int = 100,
        output_type: OutputType = OutputType.PSEUDOBULK,
        seed: int | None = None,
    ) -> PredictionResult:
        """Predict perturbation response for a single perturbation.

        Parameters
        ----------
        control_adata : AnnData
            Control cells to use as baseline.
            - .X: Expression matrix (cells x genes)
        perturbation : PerturbationSpec
            Specification of perturbation to predict.
        gene_set : GeneSet
            Genes to include in prediction output.
        n_uncertainty_samples : int
            Number of bootstrap samples for uncertainty.
        output_type : OutputType
            Desired output format. Must be PSEUDOBULK for this predictor.
        seed : int | None
            Random seed for reproducibility.

        Returns
        -------
        PredictionResult
            Complete prediction with uncertainty and provenance.

        Raises
        ------
        RuntimeError
            If predictor not fitted.
        ValueError
            If output_type not supported or genes not in training data.
        """
        if not self._fitted:
            raise RuntimeError("Predictor not fitted. Call fit() first.")

        if output_type != OutputType.PSEUDOBULK:
            raise ValueError(f"Unsupported output_type: {output_type}")

        # Validate gene_set against training genes
        gene_to_idx = {g: i for i, g in enumerate(self._gene_names)}
        missing = set(gene_set) - set(gene_to_idx.keys())
        if missing:
            raise ValueError(f"Genes not in training data: {list(missing)[:5]}")

        idx = [gene_to_idx[g] for g in gene_set]

        # Get perturbation effect
        pert_id = perturbation.target_genes[0]
        if pert_id in self._perturbation_effects:
            effect = self._perturbation_effects[pert_id]
        else:
            # Unseen perturbation: use global mean effect
            effect = self._global_mean_effect

        # Compute control pseudobulk
        def to_dense(x: Any) -> np.ndarray:
            if hasattr(x, "toarray"):
                return x.toarray()
            return np.asarray(x)

        ctrl_X = to_dense(control_adata.X)
        ctrl_mean = ctrl_X.mean(axis=0).astype(np.float32)

        # Prediction = control_mean + learned_effect
        predicted = (ctrl_mean + effect)[idx].astype(np.float32)

        # Bootstrap uncertainty estimation
        uncertainty = self._compute_bootstrap_uncertainty(
            ctrl_X,
            effect,
            idx,
            n_samples=n_uncertainty_samples,
            seed=seed,
        )

        # Build result with full provenance
        return PredictionResult(
            perturbation=perturbation,
            predicted_expression=predicted,
            gene_names=list(gene_set),
            output_type=OutputType.PSEUDOBULK,
            uncertainty=uncertainty,
            model_id=self.model_id,
            model_version=self.model_version,
            inference_config=InferenceConfig(
                seed=seed,
                n_uncertainty_samples=n_uncertainty_samples,
            ),
            expression_space=ExpressionSpace.LOG1P,
            gene_reference=GeneReference.from_list(list(gene_set)),
        )

    def predict_batch(
        self,
        control_adata: AnnData,
        perturbations: list[PerturbationSpec],
        gene_set: GeneSet,
        *,
        n_uncertainty_samples: int = 100,
        output_type: OutputType = OutputType.PSEUDOBULK,
        seed: int | None = None,
    ) -> list[PredictionResult]:
        """Predict for multiple perturbations.

        Parameters
        ----------
        control_adata : AnnData
            Control cells shared across all perturbations.
        perturbations : list[PerturbationSpec]
            List of perturbations to predict.
        gene_set : GeneSet
            Genes to include in predictions.
        n_uncertainty_samples : int
            Number of bootstrap samples for uncertainty.
        output_type : OutputType
            Desired output format.
        seed : int | None
            Random seed for reproducibility.

        Returns
        -------
        list[PredictionResult]
            List of predictions in same order as input perturbations.
        """
        return [
            self.predict(
                control_adata,
                pert,
                gene_set,
                n_uncertainty_samples=n_uncertainty_samples,
                output_type=output_type,
                seed=seed,
            )
            for pert in perturbations
        ]

    # =========================================================================
    # Internal Methods
    # =========================================================================

    def _compute_bootstrap_uncertainty(
        self,
        ctrl_X: np.ndarray,
        effect: np.ndarray,
        idx: list[int],
        *,
        n_samples: int = 100,
        seed: int | None = None,
    ) -> UncertaintyEstimate:
        """Compute bootstrap uncertainty from control cell resampling.

        Parameters
        ----------
        ctrl_X : np.ndarray
            Control cell expression matrix (n_cells, n_genes).
        effect : np.ndarray
            Perturbation effect vector (n_genes,).
        idx : list[int]
            Gene indices to include.
        n_samples : int
            Number of bootstrap samples.
        seed : int | None
            Random seed.

        Returns
        -------
        UncertaintyEstimate
            Bootstrap uncertainty with std and confidence intervals.
        """
        rng = np.random.default_rng(seed or self.seed)
        n_cells = ctrl_X.shape[0]
        bootstrap_preds = []

        for _ in range(n_samples):
            sample_idx = rng.choice(n_cells, size=n_cells, replace=True)
            sample_mean = ctrl_X[sample_idx].mean(axis=0)
            sample_pred = (sample_mean + effect)[idx]
            bootstrap_preds.append(sample_pred)

        bootstrap_preds = np.stack(bootstrap_preds)
        std = bootstrap_preds.std(axis=0).astype(np.float32)

        # Compute 95% confidence intervals
        lower = np.percentile(bootstrap_preds, 2.5, axis=0).astype(np.float32)
        upper = np.percentile(bootstrap_preds, 97.5, axis=0).astype(np.float32)

        return UncertaintyEstimate(
            method=UncertaintyMethod.BOOTSTRAP,
            std=std,
            n_samples=n_samples,
            confidence_lower=lower,
            confidence_upper=upper,
            confidence_level=0.95,
        )
