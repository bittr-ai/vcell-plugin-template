"""
Contract tests for MyDatasetAdapter.

These tests verify that the dataset adapter implementation conforms to the
vcell-core PerturbationDataset protocol. They cover:

1. Protocol compliance (structural typing)
2. Required properties (dataset_id, gene_names, etc.)
3. Control cell access with batch stratification
4. Perturbation access and iteration
5. Expression space reporting
6. Gene reference validation
7. Pseudobulk aggregation

Run with: pytest tests/contract/test_dataset_contract.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from vcell.contracts import (
    ExpressionSpace,
    GeneReference,
    PerturbationDataset,
    PerturbationSpec,
)

from vcell_plugin_example import MyDatasetAdapter


class TestDatasetProtocolCompliance:
    """Verify structural typing compliance with PerturbationDataset protocol."""

    def test_implements_perturbation_dataset_protocol(self, my_dataset):
        """Dataset must be recognized as PerturbationDataset via structural typing."""
        assert isinstance(my_dataset, PerturbationDataset)


class TestRequiredProperties:
    """Test required protocol properties."""

    def test_dataset_id_is_stable(self, my_dataset):
        """dataset_id should be stable and non-empty."""
        assert my_dataset.dataset_id
        assert my_dataset.dataset_id == my_dataset.dataset_id  # Consistent

    def test_n_perturbations_excludes_controls(self, my_dataset):
        """n_perturbations should exclude control cells."""
        assert my_dataset.n_perturbations > 0
        assert my_dataset.control_label not in my_dataset.perturbation_ids

    def test_n_genes_is_positive(self, my_dataset):
        """n_genes should be positive."""
        assert my_dataset.n_genes > 0

    def test_n_cells_is_positive(self, my_dataset):
        """n_cells should be positive."""
        assert my_dataset.n_cells > 0

    def test_gene_names_length_matches_n_genes(self, my_dataset):
        """len(gene_names) should equal n_genes."""
        assert len(my_dataset.gene_names) == my_dataset.n_genes

    def test_perturbation_ids_length_matches_n_perturbations(self, my_dataset):
        """len(perturbation_ids) should equal n_perturbations."""
        assert len(my_dataset.perturbation_ids) == my_dataset.n_perturbations

    def test_len_equals_n_perturbations(self, my_dataset):
        """__len__() should equal n_perturbations."""
        assert len(my_dataset) == my_dataset.n_perturbations

    def test_metadata_includes_required_fields(self, my_dataset):
        """metadata should include control_label and perturbation_column."""
        assert "control_label" in my_dataset.metadata
        assert "perturbation_column" in my_dataset.metadata


class TestExpressionSpace:
    """Test expression space reporting."""

    def test_expression_space_returns_valid_enum(self, my_dataset):
        """expression_space should return valid ExpressionSpace enum."""
        assert isinstance(my_dataset.expression_space, ExpressionSpace)

    def test_expression_space_log1p_for_normalized_data(self, my_dataset):
        """Default fixture should report LOG1P expression space."""
        assert my_dataset.expression_space == ExpressionSpace.LOG1P

    def test_expression_space_raw_for_counts(self, my_dataset_raw):
        """RAW fixture should report RAW expression space."""
        assert my_dataset_raw.expression_space == ExpressionSpace.RAW


class TestGeneReference:
    """Test gene reference for alignment validation."""

    def test_gene_reference_returns_gene_reference(self, my_dataset):
        """gene_reference should return GeneReference instance."""
        assert isinstance(my_dataset.gene_reference, GeneReference)

    def test_gene_reference_matches_gene_names(self, my_dataset):
        """gene_reference.gene_names should match gene_names exactly."""
        assert list(my_dataset.gene_reference.gene_names) == my_dataset.gene_names

    def test_gene_reference_has_source(self, my_dataset):
        """gene_reference should have reference_source set."""
        assert my_dataset.gene_reference.reference_source is not None


class TestControlCells:
    """Test get_control_cells() method."""

    def test_returns_only_controls(self, my_dataset):
        """Should return only control cells."""
        controls = my_dataset.get_control_cells()
        labels = set(controls.obs["target_gene"].astype(str))
        assert labels == {my_dataset.control_label}

    def test_respects_control_label_override(self, adata_small_contract):
        """Should respect control_label parameter override."""
        # Create dataset with different default
        dataset = MyDatasetAdapter(
            adata=adata_small_contract,
            control_label="other-label",
            perturbation_key="target_gene",
        )
        # Override to get actual controls
        controls = dataset.get_control_cells(control_label="non-targeting")
        assert controls.n_obs > 0

    def test_batch_filtering(self, my_dataset):
        """Should filter by batch when specified."""
        all_controls = my_dataset.get_control_cells()
        batch1_controls = my_dataset.get_control_cells(batch="B1")

        # Should return subset
        assert batch1_controls.n_obs <= all_controls.n_obs
        assert all(batch1_controls.obs["batch"].astype(str) == "B1")

    def test_max_cells_subsampling(self, my_dataset):
        """Should subsample when max_cells specified."""
        controls = my_dataset.get_control_cells(max_cells=5, seed=42)
        assert controls.n_obs <= 5

    def test_seed_reproducibility(self, my_dataset):
        """Same seed should give same subsample."""
        c1 = my_dataset.get_control_cells(max_cells=5, seed=42)
        c2 = my_dataset.get_control_cells(max_cells=5, seed=42)

        # Check same cells returned
        import scipy.sparse as sp

        x1 = c1.X.toarray() if sp.issparse(c1.X) else c1.X
        x2 = c2.X.toarray() if sp.issparse(c2.X) else c2.X
        np.testing.assert_array_equal(x1, x2)

    def test_raises_for_missing_batch_key(self, adata_small_contract):
        """Should raise KeyError when batch_key not in obs."""
        # Create dataset without batch_key
        adata_no_batch = adata_small_contract.copy()
        del adata_no_batch.obs["batch"]

        dataset = MyDatasetAdapter(
            adata=adata_no_batch,
            batch_key=None,
            perturbation_key="target_gene",
        )

        with pytest.raises(KeyError):
            dataset.get_control_cells(batch="B1", batch_key="batch")


class TestPerturbationAccess:
    """Test perturbation access methods."""

    def test_get_perturbation_cells_returns_correct_cells(self, my_dataset):
        """Should return cells for specific perturbation."""
        pid = my_dataset.perturbation_ids[0]
        cells = my_dataset.get_perturbation_cells(pid)

        assert cells.n_obs > 0
        assert all(cells.obs["target_gene"].astype(str) == pid)

    def test_get_perturbation_cells_raises_for_unknown(self, my_dataset):
        """Should raise KeyError for unknown perturbation."""
        with pytest.raises(KeyError):
            my_dataset.get_perturbation_cells("NONEXISTENT")

    def test_get_perturbation_spec_returns_valid_spec(self, my_dataset):
        """Should return valid PerturbationSpec."""
        pid = my_dataset.perturbation_ids[0]
        spec = my_dataset.get_perturbation_spec(pid)

        assert isinstance(spec, PerturbationSpec)
        assert spec.target_genes == [pid]

    def test_get_perturbation_spec_raises_for_unknown(self, my_dataset):
        """Should raise KeyError for unknown perturbation."""
        with pytest.raises(KeyError):
            my_dataset.get_perturbation_spec("NONEXISTENT")


class TestIteration:
    """Test iterate_perturbations() method."""

    def test_excludes_controls_by_default(self, my_dataset):
        """iterate_perturbations should exclude controls by default."""
        pids = [pid for pid, _ in my_dataset.iterate_perturbations()]
        assert my_dataset.control_label not in pids
        assert set(pids) == set(my_dataset.perturbation_ids)

    def test_includes_controls_when_requested(self, my_dataset):
        """iterate_perturbations(include_controls=True) includes controls."""
        pids = [pid for pid, _ in my_dataset.iterate_perturbations(include_controls=True)]
        assert my_dataset.control_label in pids

    def test_yields_correct_cells(self, my_dataset):
        """Each iteration should yield matching cells."""
        for pid, cells in my_dataset.iterate_perturbations():
            assert all(cells.obs["target_gene"].astype(str) == pid)


class TestPseudobulk:
    """Test pseudobulk aggregation."""

    def test_get_pseudobulk_shape(self, my_dataset):
        """Pseudobulk should have (n_genes,) shape."""
        pid = my_dataset.perturbation_ids[0]
        pb = my_dataset.get_pseudobulk(pid)

        assert pb.shape == (my_dataset.n_genes,)
        assert pb.dtype == np.float32

    def test_aggregation_methods(self, my_dataset):
        """Should support mean, median, sum aggregation."""
        pid = my_dataset.perturbation_ids[0]

        mean_pb = my_dataset.get_pseudobulk(pid, aggregation="mean")
        median_pb = my_dataset.get_pseudobulk(pid, aggregation="median")
        sum_pb = my_dataset.get_pseudobulk(pid, aggregation="sum")

        # All should have correct shape
        assert mean_pb.shape == (my_dataset.n_genes,)
        assert median_pb.shape == (my_dataset.n_genes,)
        assert sum_pb.shape == (my_dataset.n_genes,)

    def test_invalid_aggregation_raises(self, my_dataset):
        """Should raise ValueError for invalid aggregation."""
        pid = my_dataset.perturbation_ids[0]

        with pytest.raises(ValueError, match="aggregation"):
            my_dataset.get_pseudobulk(pid, aggregation="invalid")


class TestConvenienceMethods:
    """Test optional convenience methods."""

    def test_get_batch_ids(self, my_dataset):
        """Should return unique batch IDs."""
        batch_ids = my_dataset.get_batch_ids()
        assert len(batch_ids) > 0
        assert all(isinstance(b, str) for b in batch_ids)

    def test_subset_genes(self, my_dataset):
        """subset_genes should create restricted view."""
        gene_subset = my_dataset.gene_names[:5]
        subset_dataset = my_dataset.subset_genes(gene_subset)

        assert subset_dataset.n_genes == len(gene_subset)
        assert subset_dataset.gene_names == gene_subset

    def test_subset_genes_raises_for_missing(self, my_dataset):
        """subset_genes should raise for missing genes."""
        with pytest.raises(ValueError, match="not in dataset"):
            my_dataset.subset_genes(["NONEXISTENT"])
