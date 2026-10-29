# Snapshot notes

## v1.0.1 — private prepublication snapshot

This version adds the root reproduction command, automatic Table 1 export,
a complete dependency lock, paper-to-file map, citation metadata, and validation
from a fresh environment. It retains the original v1.0.0 snapshot in Git history;
no existing version tag is moved.

This snapshot contains the experiment sources, synthetic input data, complete
saved results, pinned direct and transitive dependencies, tests, figure builders,
and an automatic Table 1 export. The numerical snapshot derives from manuscript
commit `3c3702bb31e99628c98a862c2d3a026fde88cef7`; the preparation changes are
recorded in `PUBLICATION.json`.

The repository remains private. A tag and a local ZIP preserve a specific
version without making it public. No public release, DOI deposit, or Zenodo
integration has been authorized or enabled.

For eventual submission/publication, the authors can supply the frozen ZIP
through the journal's supplementary-material process or an approved archival
repository, and cite that exact version in the availability statement. A GitHub
link identifies the development repository; it does not replace an archival
snapshot. Public visibility and an archival deposit require a separate decision
by the authors. No distribution license has been selected; that decision also
remains with the authors before public release.

## Guidance used to organize this package

- SIAM Journal on Scientific Computing, author instructions and reproducibility
  guidelines: dedicated paper package, settings and README, and a frozen copy.
  https://epubs.siam.org/journal/sisc/instructions-for-authors
- LLNL software FAQ: documentation, version tags, and release notes.
  https://software.llnl.gov/about/faq/
- Sandia HamiltonianOpInf: a paper-specific applied-mathematics repository.
  https://github.com/sandialabs/HamiltonianOpInf
- GitHub citation files: machine-readable citation metadata.
  https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files

These references guide the package structure; they do not certify the results
or imply national-laboratory affiliation. No journal badge is claimed.
