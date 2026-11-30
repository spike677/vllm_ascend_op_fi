# Evidence boundaries

- `targeted-cpu.log` is the earlier 14-test run, retained for audit only. Final targeted validation is `final-focused-cpu.log`: 28 run, 26 passed, 2 unchanged retired-research skips; includes all 14 new tests.
- Full CPU snapshots omit release artifacts, .git, and files larger than 5 MB. Missing artifacts/driver libraries and isolated-module import issues are limitations of this no-device environment. Neither full run is a release gate pass.
- Full raw candidate run predates corrections to three test-only catalog count expectations. Production source is unchanged. Those modules and the 14 new tests were rerun after corrections (`final-focused-cpu.log`: 26 passed, 2 skips; `product-scope-final-cpu.log`: 5 passed); see final focused log and source match.
- No NPU acceptance was executed. Card holders were not stopped. Numerical BF16 diagnostic is not a pass (<1e-3 gate unmet).
- `source-manifest.json` records development working-file bytes, not a frozen release package. `dependency-sha256.json` lists existing dependencies; protected-source-comparison records unchanged legacy runtime/sites.
