# Version notes

## Development after v1.0.1

The repository was renamed to `g-equiv-gw-numerics` on 29 October 2026.
Existing commits and version tags are unchanged.

The implementation now lives in `planar_c2/`, with tests, saved data, reference
figures, and documentation in separate directories. Unused experiment drivers
and duplicate plotting/report code were removed. The reproduction commands
still generate Table 1 and Figures 4–8 from the same numerical snapshot.

The ten scientific artifacts and reference images are unchanged. Original
source hashes remain inside the saved results. Fresh computations record hashes
of the current package. See [validation.md](validation.md) for the checks on the
reorganized implementation.

## v1.0.1

Frozen commit: `4ffc5a8dc6710874930c073c38cb79cd5f666618`.

Added the root reproduction command, Table 1 export, complete dependency lock,
paper-to-file map, citation metadata, and independent full-run validation.
The original directory structure and instructions remain at this tag.

The dataset derives from manuscript commit
`3c3702bb31e99628c98a862c2d3a026fde88cef7`. The preparation record and validation
are preserved in [provenance-v1.0.1.json](provenance-v1.0.1.json) and
[verification-v1.0.1.json](verification-v1.0.1.json).

The repository remains private while the manuscript is in preparation. The
authors will select a distribution license and archival destination before
public release.
