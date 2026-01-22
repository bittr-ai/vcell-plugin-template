"""
Example Dataset Adapter implementation for vcell-core.

This module demonstrates how to implement a custom dataset adapter that:
1. Follows the vcell-core PerturbationDataset protocol
2. Supports batch-stratified control access
3. Reports explicit expression space
4. Provides gene reference for alignment validation

The adapter wraps AnnData objects and implements all required protocol methods
using structural typing (no inheritance required).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from numpy.typing import NDArray

# vcell-core imports for types and protocols
from vcell.contracts import (
    ExpressionSpace,
    GeneReference,
    PerturbationSpec,
    PerturbationType,
)


def _detect_expression_space(adata: AnnData) -> ExpressionSpace:
    """Detect expression space from AnnData using heuristics.

    Parameters
    ----------
    adata : AnnData
        AnnData object to analyze.

    Returns
    -------
    ExpressionSpace
        Detected expression space (RAW, LOG1P, or OTHER).
    """
    # Check explicit metadata first
    if "vcell" in adata.uns:
        space = adata.uns["vcell"].get("expression_space")
        if space:
            try:
                return ExpressionSpace(space)
            except ValueError:
                pass

    # Heuristic from dtype and values
    X = adata.X
    if sp.issparse(X):
        dtype = X.dtype
        # Sample some values for range check
        sample = X.data[:1000] if len(X.data) > 0 else []
    else:
        dtype = np.asarray(X).dtype
        sample = np.asarray(X).ravel()[:1000]

    # Integer dtype strongly suggests RAW counts
    if np.issubdtype(dtype, np.integer):
        return ExpressionSpace.RAW

    # Float with small positive values [0, ~15) suggests log1p
    if len(sample) > 0:
        max_val = np.max(sample)
        min_val = np.min(sample)
        if min_val >= 0 and max_val < 15.0:
            return ExpressionSpace.LOG1P

    return ExpressionSpace.OTHER


@dataclass
class MyDatasetAdapter:
    """Custom dataset adapter implementing the vcell-core PerturbationDataset protocol.

    This adapter wraps an AnnData object and provides the required interface
    for vcell-core's evaluation and prediction infrastructure.

    The adapter supports:
    - Batch-stratified control access for matched-control methods
    - Explicit expression space reporting
    - Gene reference for alignment validation
    - Memory-efficient iteration over perturbations

    Parameters
    ----------
    adata : AnnData
        The underlying perturbation data with:
        - .X: Expression matrix (cells x genes), typically log-normalized
        - .obs[perturbation_key]: Perturbation labels
        - .obs[batch_key]: Batch labels (optional)
        - .var_names: Gene identifiers
    perturbation_key : str
        Column in .obs containing perturbation labels.
    control_label : str
        Value identifying control cells in perturbation_key.
    batch_key : str | None
        Column in .obs containing batch labels.
    perturbation_type : PerturbationType
        Default perturbation type for this dataset.

    Example:
        >>> adata = ad.read_h5ad("experiment.h5ad")
        >>> dataset = MyDatasetAdapter(adata=adata)
        >>> controls = dataset.get_control_cells(batch="batch1")
        >>> for pert_id, cells in dataset.iterate_perturbations():
        ...     print(f"{pert_id}: {cells.n_obs} cells")
    """

    adata: AnnData
    perturbation_key: str = "target_gene"
    control_label: str = "non-targeting"
    batch_key: str | None = "batch"
    perturbation_type: PerturbationType = PerturbationType.CRISPR_I
    _source_path: Path | None = field(default=None, repr=False)

    # =========================================================================
    # Factory Methods
    # =========================================================================

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        backed: bool | None = None,
        **kwargs: Any,
    ) -> "MyDatasetAdapter":
        """Load dataset from h5ad file.

        Parameters
        ----------
        path : str | Path
            Path to h5ad file.
        backed : bool | None
            Use backed mode for memory efficiency.
            If None, auto-detects based on file size (>1GB = backed).
        **kwargs
            Additional arguments passed to constructor.

        Returns
        -------
        MyDatasetAdapter
            Dataset adapter wrapping the loaded AnnData.

        Raises
        ------
        FileNotFoundError
            If file does not exist.
        """
        import anndata as ad

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Auto-detect backed mode
        if backed is None:
            backed = path.stat().st_size > 1024**3  # >1GB

        adata = ad.read_h5ad(path, backed="r" if backed else None)
        return cls(adata=adata, _source_path=path, **kwargs)

    # =========================================================================
    # Required Properties (PerturbationDataset protocol)
    # =========================================================================

    @property
    def dataset_id(self) -> str:
        """Unique identifier for this dataset.

        Derived from source path if available, otherwise "custom-inmemory".
        """
        if self._source_path:
            return f"my-dataset-{self._source_path.stem}"
        return "my-dataset-inmemory"

    @property
    def n_perturbations(self) -> int:
        """Number of perturbations (excluding controls)."""
        return len(self.perturbation_ids)

    @property
    def n_genes(self) -> int:
        """Number of genes in the dataset."""
        return self.adata.n_vars

    @property
    def n_cells(self) -> int:
        """Total number of cells including controls."""
        return self.adata.n_obs

    @property
    def gene_names(self) -> list[str]:
        """Ordered list of gene identifiers."""
        return list(self.adata.var_names)

    @property
    def perturbation_ids(self) -> list[str]:
        """Sorted list of perturbation IDs (excluding controls)."""
        all_perts = set(self.adata.obs[self.perturbation_key].astype(str))
        return sorted([p for p in all_perts if p != self.control_label])

    @property
    def metadata(self) -> dict[str, Any]:
        """Dataset metadata for provenance tracking."""
        return {
            "dataset_id": self.dataset_id,
            "control_label": self.control_label,
            "perturbation_column": self.perturbation_key,
            "batch_key": self.batch_key,
            "perturbation_type": self.perturbation_type.value,
            "n_perturbations": self.n_perturbations,
            "n_genes": self.n_genes,
            "n_cells": self.n_cells,
            "source": "My Lab Perturb-seq",
        }

    @property
    def expression_space(self) -> ExpressionSpace:
        """Expression space of .X matrix.

        Detected automatically from dtype and value range, or from
        explicit metadata in .uns["vcell"]["expression_space"].
        """
        return _detect_expression_space(self.adata)

    @property
    def gene_reference(self) -> GeneReference:
        """Canonical gene axis reference for alignment validation.

        Use this to validate that predictions and evaluation data
        have matching gene axes before computing metrics.
        """
        return GeneReference.from_list(
            self.gene_names,
            reference_source=self.dataset_id,
        )

    def __len__(self) -> int:
        """Number of perturbations (excluding controls)."""
        return self.n_perturbations

    # =========================================================================
    # Core Methods (PerturbationDataset protocol)
    # =========================================================================

    def get_control_cells(
        self,
        *,
        cell_context: str | None = None,
        batch: str | None = None,
        batch_key: str | None = None,
        control_label: str | None = None,
        max_cells: int | None = None,
        seed: int | None = None,
    ) -> AnnData:
        """Get control cells with optional filtering.

        Supports batch stratification for matched-control methods that
        require controls from the same batch as perturbed cells.

        Parameters
        ----------
        cell_context : str | None
            Filter to specific cell type (if "cell_type" column exists).
        batch : str | None
            Filter to specific batch. Required for matched-control methods.
        batch_key : str | None
            Column containing batch labels. Defaults to self.batch_key.
        control_label : str | None
            Override default control label.
        max_cells : int | None
            Maximum cells to return (random sample if exceeded).
        seed : int | None
            Random seed for reproducible subsampling.

        Returns
        -------
        AnnData
            Control cells matching the specified criteria.

        Raises
        ------
        KeyError
            If batch_key not found when batch filtering is requested.
        """
        # Resolve parameters
        ctrl_label = control_label or self.control_label
        bkey = batch_key or self.batch_key

        # Build selection mask
        mask = self.adata.obs[self.perturbation_key].astype(str) == ctrl_label

        # Cell context filter
        if cell_context is not None:
            if "cell_type" not in self.adata.obs:
                raise KeyError("cell_type column not in obs")
            mask = mask & (self.adata.obs["cell_type"].astype(str) == cell_context)

        # Batch filter
        if batch is not None:
            if bkey is None or bkey not in self.adata.obs:
                raise KeyError(f"batch_key '{bkey}' not in obs")
            mask = mask & (self.adata.obs[bkey].astype(str) == batch)

        controls = self.adata[mask].copy()

        # Subsample if needed
        if max_cells is not None and controls.n_obs > max_cells:
            rng = np.random.default_rng(seed)
            idx = rng.choice(controls.n_obs, size=max_cells, replace=False)
            controls = controls[idx].copy()

        return controls

    def get_perturbation_cells(
        self,
        perturbation_id: str,
        *,
        include_escapers: bool = False,
    ) -> AnnData:
        """Get cells for a specific perturbation.

        Parameters
        ----------
        perturbation_id : str
            Identifier of the perturbation.
        include_escapers : bool
            Whether to include cells classified as escapers.
            (Not implemented in this example)

        Returns
        -------
        AnnData
            Cells for the specified perturbation.

        Raises
        ------
        KeyError
            If perturbation_id not found.
        """
        _ = include_escapers  # Not implemented in this example

        mask = self.adata.obs[self.perturbation_key].astype(str) == perturbation_id
        if not mask.any():
            raise KeyError(f"Perturbation not found: {perturbation_id}")

        return self.adata[mask].copy()

    def get_perturbation_spec(
        self,
        perturbation_id: str,
    ) -> PerturbationSpec:
        """Get PerturbationSpec for a perturbation.

        Parameters
        ----------
        perturbation_id : str
            Identifier of the perturbation.

        Returns
        -------
        PerturbationSpec
            Specification describing the perturbation.

        Raises
        ------
        KeyError
            If perturbation_id not found.
        """
        if perturbation_id not in self.perturbation_ids:
            raise KeyError(f"Perturbation not found: {perturbation_id}")

        return PerturbationSpec(
            target_genes=[perturbation_id],
            perturbation_type=self.perturbation_type,
        )

    def iterate_perturbations(
        self,
        *,
        include_controls: bool = False,
    ) -> Iterator[tuple[str, AnnData]]:
        """Memory-efficient iteration over perturbations.

        Parameters
        ----------
        include_controls : bool
            Whether to include control cells as a "perturbation".

        Yields
        ------
        tuple[str, AnnData]
            Tuples of (perturbation_id, cells_adata).
        """
        perts = sorted(set(self.adata.obs[self.perturbation_key].astype(str)))

        for pid in perts:
            if not include_controls and pid == self.control_label:
                continue
            yield pid, self.get_perturbation_cells(pid)

    def get_pseudobulk(
        self,
        perturbation_id: str,
        *,
        aggregation: Literal["mean", "median", "sum"] = "mean",
    ) -> NDArray[np.float32]:
        """Get pseudobulk expression for a perturbation.

        Parameters
        ----------
        perturbation_id : str
            Identifier of the perturbation.
        aggregation : str
            Aggregation method ("mean", "median", "sum").

        Returns
        -------
        NDArray[np.float32]
            1D array of aggregated expression values, shape (n_genes,).

        Raises
        ------
        ValueError
            If aggregation method not supported.
        """
        cells = self.get_perturbation_cells(perturbation_id)

        X = cells.X
        if sp.issparse(X):
            X = X.toarray()
        X = np.asarray(X)

        if aggregation == "mean":
            return X.mean(axis=0).astype(np.float32)
        elif aggregation == "median":
            return np.median(X, axis=0).astype(np.float32)
        elif aggregation == "sum":
            return X.sum(axis=0).astype(np.float32)
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

    # =========================================================================
    # Optional Convenience Methods
    # =========================================================================

    def get_batch_ids(self) -> list[str]:
        """Get unique batch identifiers.

        Returns
        -------
        list[str]
            Sorted list of batch IDs, or empty list if no batch column.
        """
        if self.batch_key is None or self.batch_key not in self.adata.obs:
            return []
        return sorted(set(self.adata.obs[self.batch_key].astype(str)))

    def subset_genes(self, gene_set: list[str]) -> "MyDatasetAdapter":
        """Create view restricted to specified genes.

        Parameters
        ----------
        gene_set : list[str]
            Genes to include. Must be subset of dataset genes.

        Returns
        -------
        MyDatasetAdapter
            New adapter restricted to gene_set.

        Raises
        ------
        ValueError
            If gene_set contains genes not in dataset.
        """
        missing = set(gene_set) - set(self.gene_names)
        if missing:
            raise ValueError(f"Genes not in dataset: {list(missing)[:10]}")

        adata_subset = self.adata[:, gene_set].copy()
        return MyDatasetAdapter(
            adata=adata_subset,
            perturbation_key=self.perturbation_key,
            control_label=self.control_label,
            batch_key=self.batch_key,
            perturbation_type=self.perturbation_type,
        )
