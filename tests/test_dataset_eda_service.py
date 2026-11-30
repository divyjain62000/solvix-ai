import pytest
from unittest.mock import AsyncMock, MagicMock

from backend.application.dataset_eda_service import DatasetEDAService
from backend.core.eda.models import EDAResult
from backend.core.profiling.models import DatasetProfile


@pytest.fixture
def metadata():
    data = MagicMock()
    data.active_version_id = "v1"
    data.processing_mode = "in_memory"
    data.ingestion_config = {"chunk_size": 100}
    return data


@pytest.fixture
def profile():
    return DatasetProfile(
        dataset_id="dataset_1",
        total_rows=5,
        total_columns=2,
    )


@pytest.fixture
def eda_result():
    return EDAResult(
        dataset_id="dataset_1",
        version_id="v1",
        rows_analyzed=5,
        processing_mode="in_memory",
    )


@pytest.fixture
def repositories(metadata, profile, eda_result):
    eda = MagicMock()
    eda.analyze.return_value = eda_result

    eda.analyze_chunks.return_value = EDAResult(
        dataset_id="dataset_1",
        version_id="v1",
        rows_analyzed=5,
        processing_mode="chunked",
    )

    dataset_repository = MagicMock()
    dataset_repository.version_exists.return_value = True
    dataset_repository.load_dataframe.return_value = MagicMock()

    dataset_repository.load_chunks.side_effect = lambda *args: iter([])

    metadata_repository = MagicMock()
    metadata_repository.get_by_id = AsyncMock(return_value=metadata)

    profile_repository = MagicMock()
    profile_repository.get_by_version = AsyncMock(return_value=profile)

    service = DatasetEDAService(
        eda_service=eda,
        dataset_repository=dataset_repository,
        metadata_repository=metadata_repository,
        profile_repository=profile_repository,
    )

    return {
        "service": service,
        "eda": eda,
        "dataset": dataset_repository,
        "metadata": metadata_repository,
        "profiles": profile_repository,
    }


# ---------------------------------------------------------
# In-memory processing
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_analyze_in_memory_dataset(
    repositories,
    eda_result,
):
    result = await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    assert result == eda_result

    repositories["dataset"].load_dataframe.assert_called_once_with(
        "dataset_1",
        "v1",
    )

    repositories["eda"].analyze.assert_called_once()


@pytest.mark.asyncio
async def test_analyze_specific_version(repositories):
    await repositories["service"].analyze_dataset(
        dataset_id="dataset_1",
        version_id="v2",
    )

    repositories["dataset"].version_exists.assert_called_once_with(
        "dataset_1",
        "v2",
    )

    repositories["profiles"].get_by_version.assert_called_once_with(
        "dataset_1",
        "v2",
    )


@pytest.mark.asyncio
async def test_analyze_passes_custom_options(repositories):
    await repositories["service"].analyze_dataset(
        dataset_id="dataset_1",
        method="spearman",
        bins=20,
        distribution_columns=["age"],
        relationship_pairs=[("age", "salary")],
        max_relationship_pairs=10,
    )

    kwargs = repositories["eda"].analyze.call_args.kwargs

    assert kwargs["method"] == "spearman"
    assert kwargs["bins"] == 20
    assert kwargs["distribution_columns"] == ["age"]
    assert kwargs["relationship_pairs"] == [("age", "salary")]
    assert kwargs["max_relationship_pairs"] == 10


# ---------------------------------------------------------
# Chunked processing
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_analyze_chunked_dataset(repositories):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    result = await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    assert result.processing_mode == "chunked"

    repositories["eda"].analyze_chunks.assert_called_once()

    repositories["dataset"].load_dataframe.assert_not_called()


@pytest.mark.asyncio
async def test_chunked_analysis_uses_correct_chunk_size(
    repositories,
):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    repositories["metadata"].get_by_id.return_value.ingestion_config = {
        "chunk_size": 250
    }

    await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    chunks_factory = repositories["eda"].analyze_chunks.call_args.kwargs[
        "chunks_factory"
    ]

    chunks_factory()

    repositories["dataset"].load_chunks.assert_called_once_with(
        "dataset_1",
        "v1",
        250,
    )


@pytest.mark.asyncio
async def test_chunked_analysis_uses_requested_version(
    repositories,
):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    await repositories["service"].analyze_dataset(
        dataset_id="dataset_1",
        version_id="v3",
    )

    chunks_factory = repositories["eda"].analyze_chunks.call_args.kwargs[
        "chunks_factory"
    ]

    chunks_factory()

    repositories["dataset"].load_chunks.assert_called_once_with(
        "dataset_1",
        "v3",
        100,
    )


# ---------------------------------------------------------
# Validation and error handling
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_rejects_empty_dataset_id(repositories):
    with pytest.raises(ValueError):
        await repositories["service"].analyze_dataset("")


@pytest.mark.asyncio
async def test_rejects_whitespace_dataset_id(repositories):
    with pytest.raises(ValueError):
        await repositories["service"].analyze_dataset("   ")


@pytest.mark.asyncio
async def test_dataset_not_found(repositories):
    repositories["metadata"].get_by_id.return_value = None

    with pytest.raises(ValueError, match="Dataset not found"):
        await repositories["service"].analyze_dataset("dataset_1")


@pytest.mark.asyncio
async def test_rejects_empty_version_id(repositories):
    with pytest.raises(ValueError, match="version ID"):
        await repositories["service"].analyze_dataset(
            "dataset_1",
            version_id="",
        )


@pytest.mark.asyncio
async def test_rejects_whitespace_version_id(repositories):
    with pytest.raises(ValueError, match="version ID"):
        await repositories["service"].analyze_dataset(
            "dataset_1",
            version_id="   ",
        )


@pytest.mark.asyncio
async def test_version_file_not_found(repositories):
    repositories["dataset"].version_exists.return_value = False

    with pytest.raises(FileNotFoundError):
        await repositories["service"].analyze_dataset("dataset_1")

    repositories["profiles"].get_by_version.assert_not_called()


@pytest.mark.asyncio
async def test_profile_not_found(repositories):
    repositories["profiles"].get_by_version.return_value = None

    with pytest.raises(ValueError, match="Dataset profile not found"):
        await repositories["service"].analyze_dataset("dataset_1")


@pytest.mark.asyncio
async def test_invalid_processing_mode(repositories):
    repositories["metadata"].get_by_id.return_value.processing_mode = "unsupported"

    with pytest.raises(ValueError, match="Unsupported processing mode"):
        await repositories["service"].analyze_dataset("dataset_1")


@pytest.mark.asyncio
async def test_invalid_chunk_size_zero(repositories):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    repositories["metadata"].get_by_id.return_value.ingestion_config = {"chunk_size": 0}

    with pytest.raises(ValueError, match="Invalid chunk_size"):
        await repositories["service"].analyze_dataset("dataset_1")


@pytest.mark.asyncio
async def test_invalid_chunk_size_negative(repositories):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    repositories["metadata"].get_by_id.return_value.ingestion_config = {
        "chunk_size": -10
    }

    with pytest.raises(ValueError, match="Invalid chunk_size"):
        await repositories["service"].analyze_dataset("dataset_1")


@pytest.mark.asyncio
async def test_invalid_chunk_size_float(repositories):
    repositories["metadata"].get_by_id.return_value.processing_mode = "chunked"

    repositories["metadata"].get_by_id.return_value.ingestion_config = {
        "chunk_size": 100.5
    }

    with pytest.raises(ValueError, match="Invalid chunk_size"):
        await repositories["service"].analyze_dataset("dataset_1")


# ---------------------------------------------------------
# Profile and repository interaction
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_profile_is_retrieved_for_exact_version(
    repositories,
):
    await repositories["service"].analyze_dataset(
        dataset_id="dataset_1",
        version_id="v5",
    )

    repositories["profiles"].get_by_version.assert_awaited_once_with(
        "dataset_1",
        "v5",
    )


@pytest.mark.asyncio
async def test_default_version_uses_active_version(
    repositories,
):
    await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    repositories["profiles"].get_by_version.assert_awaited_once_with(
        "dataset_1",
        "v1",
    )


@pytest.mark.asyncio
async def test_metadata_repository_called_once(repositories):
    await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    repositories["metadata"].get_by_id.assert_awaited_once_with("dataset_1")


@pytest.mark.asyncio
async def test_profile_repository_called_once(repositories):
    await repositories["service"].analyze_dataset(dataset_id="dataset_1")

    repositories["profiles"].get_by_version.assert_awaited_once()
