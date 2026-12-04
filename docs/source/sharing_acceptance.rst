Verify sharing against live services
====================================

Ordinary tests use synthetic features and simulated provider boundaries; they
make no public releases. The opt-in ``test_publication_live.py`` instead uses
real Hugging Face and Zenodo clients through Dataset, Config, Pipeline,
NormativeModel and Share. Only recording processing is substituted by the
existing synthetic-feature fixture. Short HBR fits verify the software workflow,
not scientific convergence or raw EEG/MEG processing.

Designate two public, ungated repositories solely for synthetic test releases:
one reference repository and one child repository. Configure write access with
``hf auth login`` or ``HF_TOKEN`` outside test files. Set:

.. code-block:: bash

   export MEGANORM_HF_TEST_REPO="your-account/meganorm-test-reference"
   export MEGANORM_HF_TEST_CHILD_REPO="your-account/meganorm-test-child"
   export MEGANORM_SHARING_TEST_OUTPUT="/persistent/path/sharing-acceptance"
   export MEGANORM_HF_LIVE=1
   python -m pytest tests/sharing/test_publication_live.py -m 'not zenodo_live'

This publishes two synthetic Hub releases. To include the archive case, configure
``ZENODO_SANDBOX_TOKEN`` outside test files and run:

.. code-block:: bash

   export MEGANORM_ZENODO_LIVE=1
   python -m pytest tests/sharing/test_publication_live.py

The complete initial sequence publishes up to five Hub releases across the two
repositories and three Zenodo sandbox records. The sandbox case includes a
subsequent archived reference version using the exact previous release. It never
selects Zenodo production; Hugging Face still uses its real public service.

Keep the same output directory and repository IDs when retrying. It retains
version choices, exact bundles, publication journals, diagnostics and release
receipts, separately for Hub-only and sandbox cases. Existing fitted archives
are validated and reused, never regenerated under an attempted version. A fresh
local download directory is used on each invocation; completed pushes must return
stable receipts. Offline reuse is checked with socket connections forbidden.
No test deletes published releases or silently starts another archive family.

Use fresh designated repositories for a new acceptance run, or resume the
existing run from its retained directory. If that directory is lost, reconcile
the published versions and archive family before another run; do not generate
new versions blindly. Detailed interruption and denial cases remain in offline
tests rather than inducing uncertain writes on public services.

Real-recording execution and scientific assessment are separate: run the
model-sharing tutorial on suitable local cohorts, inspect processing failures,
training coverage, MCMC diagnostics and held-out predictions. A successful
provider test does not establish model convergence or scientific usefulness.
