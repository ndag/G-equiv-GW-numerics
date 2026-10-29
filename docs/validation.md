# Validation

The reorganized implementation was checked on 29 October 2026 using Python
3.14.4 and the dependency versions in `requirements-lock.txt`. The checks used a
relocated copy whose directory name contains spaces. Every root command was
invoked from an unrelated working directory.

- All **50 tests** passed, together with the small solver controls.
- A complete fresh run computed all **1,770 pairs**.
- All **23 scientific arrays** matched the saved snapshot exactly, including
  coordinates, distances, actions, raw couplings, objectives, and gaps.
- The classification predictions were byte-identical.
- Table 1 matched the verified CSV and LaTeX files byte for byte.
- All six generated figures had identical pixels for both saved and freshly
  computed inputs. PNG metadata is excluded from image comparisons.
- The ten distributed scientific artifacts and six reference images remained
  byte-identical to the files before reorganization.

Fresh numerical computation took approximately 78 seconds on the tested Mac
arm64 system; figure generation and checks take additional time. Source hashes
recorded by the fresh run identify the reorganized package. The original hashes
inside the saved snapshot remain unchanged.

[verification-current.json](verification-current.json) records the comparisons.
The earlier frozen package has its own
[verification record](verification-v1.0.1.json). These are implementation and
reproduction checks; the nonconvex GW solver values remain feasible upper bounds.
