Statistical Sister Examples
===========================

The scripts in ``examples/stat`` show how a converged fit becomes a
generative sister model in one line, and what it delivers.  Each script
is deterministic (fixed seeds) and prints whether the known truth is
covered by its intervals.  See the :doc:`user guide
</user_guide/sister_model>` for the concepts.

``sister_minimal.py``
---------------------

A noisy synthetic emission-line spectrum is fitted to the noise level;
the sister then delivers a coherent 68% profile band, a one-solve
uncertainty for the line-center intensity, and joint posteriors for the
line centroid and integrated flux, pushed through the same draws so
their correlation is preserved.

``sister_derived_quantities.py``
--------------------------------

One converged fit, one set of coherent draws, four deliverables of
different character: a value, a slope, a window integral, and a
nonlinear combination, with their full correlation matrix.  A pointwise
error bar can do none of these; coherent draws do all four at once.

``sister_trust_but_verify.py``
------------------------------

The tangent-adequacy self-check, run on a healthy fit and on a
deliberately over-parameterized one, showing how the sister flags the
directions in which its own linearized posterior should not be trusted.
