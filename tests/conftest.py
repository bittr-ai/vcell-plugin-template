"""
Test configuration and fixtures for vcell-plugin-example.

This module imports vcell-core's canonical fixture factory to ensure
contract tests use the same fixtures as vcell-core itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from anndata import AnnData

# Import vcell-core's canonical fixture factory
# This ensures we test against the same fixtures used by vcell-core
from tests.conftest import (
    CANONICAL_SEED,
    FIXTURE_CONTROL_LABEL,
    FIXTURE_PERTURBATION_COLUMN,
    FIXTURE_BATCH_KEY,
    make_synthetic_adata,
    make_synthetic_adata_reordered,
    make_synthetic_adata_missing_gene,
    make_synthetic_adata_raw_x,
)

from vcell_plugin_example import MyLinearPredictor, MyDatasetAdapter


# =============================================================================
# FIXTURES - Using vcell-core's canonical factory
# =============================================================================


@pytest.fixture
def adata_small_contract() -> AnnData:
    """Canonical synthetic fixture from vcell-core.

    This fixture is identical to vcell-core's contract test fixture,
    ensuring consistent testing across implementations.
    """
    return make_synthetic_adata()


@pytest.fixture
def adata_small_contract_reordered(adata_small_contract: AnnData) -> AnnData:
    """Gene-order-shuffled variant for alignment testing."""
    return make_synthetic_adata_reordered(adata_small_contract)


@pytest.fixture
def adata_small_contract_raw_x(adata_small_contract: AnnData) -> AnnData:
    """RAW-in-.X variant for expression space testing."""
    return make_synthetic_adata_raw_x(adata_small_contract)


# =============================================================================
# PLUGIN-SPECIFIC FIXTURES
# =============================================================================


@pytest.fixture
def my_predictor() -> MyLinearPredictor:
    """Create unfitted predictor instance."""
    return MyLinearPredictor()


@pytest.fixture
def my_predictor_fitted(adata_small_contract: AnnData) -> MyLinearPredictor:
    """Create pre-fitted predictor instance."""
    predictor = MyLinearPredictor()
    predictor.fit(
        adata_small_contract,
        control_key=FIXTURE_CONTROL_LABEL,
        perturbation_key=FIXTURE_PERTURBATION_COLUMN,
    )
    return predictor


@pytest.fixture
def my_dataset(adata_small_contract: AnnData) -> MyDatasetAdapter:
    """Create dataset adapter instance."""
    return MyDatasetAdapter(
        adata=adata_small_contract,
        perturbation_key=FIXTURE_PERTURBATION_COLUMN,
        control_label=FIXTURE_CONTROL_LABEL,
        batch_key=FIXTURE_BATCH_KEY,
    )


@pytest.fixture
def my_dataset_raw(adata_small_contract_raw_x: AnnData) -> MyDatasetAdapter:
    """Create dataset adapter with RAW expression space."""
    return MyDatasetAdapter(
        adata=adata_small_contract_raw_x,
        perturbation_key=FIXTURE_PERTURBATION_COLUMN,
        control_label=FIXTURE_CONTROL_LABEL,
        batch_key=FIXTURE_BATCH_KEY,
    )
