Release Notes
=============

This is the list of changes to Hydrostats between each release. For full details, see the commit logs at
https://github.com/BYU-Hydroinformatics/Hydrostats.

2.0.1
^^^^^

Bug Fixes:

- ``ens_brier`` and ``auroc`` now remove NaN and Inf rows before thresholding, so ``treat_data``
  sees the bad values and warns about them instead of silently treating them as events or
  non-events (#67).
- ``crps_hersbach`` now counts the adjacent intervals when the observation equals an ensemble
  member, which previously could return a CRPS of 0 (#66).

2.0.0
^^^^^

- Stable release. Includes all changes from 2.0.0rc1, plus build and release workflow fixes:
  the ``uv_build`` pin was widened and the Python version used in the publish workflow was updated.

2.0.0rc1
^^^^^^^^^^

Breaking Changes:

- Require pandas 3.0 or newer. Seasonal summary indexes now use pandas' ``str`` dtype instead of
  ``object``.

Other Changes

- Drop support for Python 3.10. Python 3.11 or newer is required.
- Replace Numba ensemble kernels with NumPy, removing Numba and llvmlite dependencies. The
  ``ens_crps(llvm=...)`` argument remains accepted for backward compatibility.

Version 1.0.0
^^^^^^^^^^^^^

- Stable release; no code changes since 1.0.0.rc1.

Version 1.0.0.rc1
^^^^^^^^^^^^^^^^^

Breaking Changes:

- Drop support for Python 2.7, 3.6 and 3.7. Minimum Python version is now 3.10.
- Raise a ValueError/TypeError instead of a RuntimeError/AssertionError for bad input in the
  following functions:

    - analyze.time_lag
    - data.merge_data
    - ens_metrics.auroc
    - ens_metrics.ens_brier
    - ens_metrics.ens_mae
    - ens_metrics.ens_me
    - ens_metrics.ens_mse
    - ens_metrics.ens_pearson_r
    - ens_metrics.ens_rmse
    - ens_metrics.skill_score
    - ens_metrics.treat_data
    - metrics.list_of_metrics
    - visual.hist
    - visual.plot
    - visual.qqplot
    - visual.scatter

Other Changes:

- Add type hints throughout the codebase for better developer experience.
- More modern documentation theme (Furo) for better readability.
- Remove `None` defaults in some metrics in ens_metrics where the value is required
- Add ruff as a linter to the development workflow for improved code quality.
- Use uv for managing development environment.
- Use ty for checking type hints in the codebase.
- Use pytest as the testing framework.

Version 0.78
^^^^^^^^^^^^
- Added the ability to use different thresholds for the ensemble forecast for the observed and ensemble forecast data in
  the hydrostats.ens_metrics.auroc() and hydrostats.ens_metrics.ens_brier() methods.
- Changes to documentation to reflect the addition of the .name and .abbr properties to metrics from the HydroErr
  package.

Version 0.77
^^^^^^^^^^^^
- Added a new rolling average feature to the hydrostats.data.daily_average(). Set rolling=True as a parameter to use the
  defaults, or specify arguments from the pandas.DataFrame.rolling() method for a custom rolling average.
- Minor changes and more coverage.

Version 0.76
^^^^^^^^^^^^
- Moved the documentation to new location at https://hydrostats.readthedocs.io/

Version 0.75
^^^^^^^^^^^^
- Minor bug fixes and changes

Version 0.74
^^^^^^^^^^^^

- Added support for parsing julian dates with the new hydrostats.data.julian_to_gregorian() function
- Added support for parsing files with julian dates in the hydrostats.data.merge_data() function.
- Added example code in the github repository, in the "Examples" directory.
