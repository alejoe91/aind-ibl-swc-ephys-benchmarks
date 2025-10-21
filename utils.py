import zarr
import numpy as np
from spikeinterface import BaseRecording


def snippet_to_zarr_group(
    recording: BaseRecording,
    zarr_root: zarr.Group,
    benchmark_name: str,
    t_start_s: float,
    snippet_duration_s: float = 0.1,
    brain_region_ids: np.ndarray | list | None = None,
    np_probe_part_number: str | None = None
):
    """
    Utility function to save a snippet to a zarr group, including the required metadata and brain regions.

    Parameters
    ----------
    recording : BaseRecording
        The recording object from which to extract the snippet.
    zarr_root : zarr.Group
        The root zarr group where the benchmark group will be created.
    benchmark_name : str
        The name of the benchmark group to create in the zarr root.
    t_start_s : float
        The start time in seconds for the snippet.
    snippet_duration_s : float, default: 0.1
        The duration of the snippet in seconds.
    brain_region_ids : np.ndarray | list | None, default: None
        An array or list of brain region IDs corresponding to each channel.
    np_probe_part_number : str | None, default: None
        The Neuropixels probe part number to use if not found in metadata.

    Returns
    -------
    zarr.Group
        The created zarr group containing the snippet and metadata.
    """
    start_frame = recording.time_to_sample_index(t_start_s)
    num_samples = int(snippet_duration_s * recording.sampling_frequency)
    end_frame = start_frame + num_samples

    # get snippet
    traces_v = recording.get_traces(start_frame=start_frame, end_frame=end_frame, return_in_uV=True) * 1e-6

    # benchmark group
    group = zarr_root.create_group(benchmark_name)
    group.attrs["sampling_frequency"] = recording.sampling_frequency

    # probe info
    probe_info = recording.get_annotation("probes_info")[0]
    np_probe_part_number_from_meta = probe_info.get("part_number")
    part_number = np_probe_part_number_from_meta or np_probe_part_number
    assert part_number is not None, "part number is a reuquired metadata"
    group.attrs["np_part_number"] = part_number

    snippet_dset = group.create_dataset(
        name="traces", 
        data=traces_v, 
        chunks=traces_v.shape,
    )
    if brain_region_ids is not None:
        assert len(brain_region_ids) == recording.get_num_channels(), "Wrong number of brain_region_ids!"
        brain_region_dset = group.create_dataset(
            name="brain_region",
            data=brain_region_ids,
            chunks=len(brain_region_ids),
            compressor=None
        )

    
    return group