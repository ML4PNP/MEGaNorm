Model-sharing transport development
===================================

Status and scope
----------------

The internal Hugging Face transport supports uploads and exact-commit downloads
of the existing validated bundles. Local verification uses synthetic HBR bundles
and a remote-service double, plus the real SDK behind an offline HTTP transport. The live service test is opt-in and must pass in an
authorized test repository before the Stage 5 remote exit gate is complete.

The public ``Share`` facade now coordinates these transports and provides exact
fetch/cache operations. Local fault-injection checks cover publication recovery,
source identity and cache integrity; live acceptance remains separate. A transport
payload receipt alone is not a completed publication. No live publication was
performed while developing this patch.

Install and authenticate
------------------------

.. code-block:: bash

   python -m pip install -e '.[sharing]'
   hf auth login

The sharing extra supports ``huggingface_hub>=1.33.0,<=2.5.0``. SDK-boundary checks
cover 1.33.0, 2.0.0 and 2.5.0; CI runs its main test suite with 2.5.0 and
the focused transport suite with the older versions. A fresh installation
selects the newest compatible version. To upgrade an existing installation,
run this from the checkout root in the environment used by your application:

.. code-block:: bash

   python -m pip install --upgrade -e '.[sharing]' huggingface_hub
   python -m pip show huggingface_hub

Restart an already running notebook kernel after installation. Installing the
extra alone can leave an existing, compatible SDK version in place.

The upload worker uses ``huggingface_hub.utils.httpx`` to select the SDK's HTTP
stack (``httpx`` on 1.x, ``httpx2`` on 2.x). This keeps transport-error retries
and response handling compatible across both major versions. Let the SDK
resolve its HTTP dependencies; a separate HTTP client pin is not required.
The required-file ignore check still uses the SDK's private ``_should_ignore``
flag because its public commit API can silently omit ignored additions. The
offline SDK tests protect this behavior, LFS request guards and retry/log
handling; rerun them when upgrading the tested SDK versions.

Use a token scoped to the intended test repository. The SDK uses its local token
store or ``HF_TOKEN``. Keep tokens out of source code, notebooks, reports and
model metadata.

Create a dedicated **public, ungated model repository** under a namespace you
may write to. This transport neither creates repositories nor changes their
visibility. ``preflight(..., write=True)`` asks the service to verify write
permission; the service checks authorization again when committing. A namespace
name does not confer permission. The canonical repository ID must match the
requested ID; renamed or transferred aliases are rejected.

Internal usage
--------------

.. code-block:: python

   from meganorm.sharing.huggingface import HuggingFaceTransport

   transport = HuggingFaceTransport()
   receipt = transport.upload_bundle(
       bundle.path,
       repo_id="your-namespace/synthetic-test-model",
       version="1.0.0",
       metadata_reviewed=True,
   )
   local = transport.download_bundle(receipt, output_dir="downloaded-model")

The bundle's ``model_id`` and ``version`` must match the destination. Export the
bundle with those values first. ``metadata_reviewed=True`` affirms that the
public labels and metadata were deliberately reviewed. It does not replace
payload validation or establish scientific applicability.

The upload uses the same privately staged bytes that passed the existing deep
bundle validation. Changing the input file after validation does not change the
upload. The version's ZIP and small identity/digest record are added in one
conditional commit. A required file excluded by repository ignore rules rejects
the entire commit; adjust those rules before retrying. The SDK may have staged
unreferenced blobs, but no partial release is committed:


.. code-block:: text

   releases/1.0.0/model.zip
   releases/1.0.0/payload.json

The transport never recursively uploads an analysis directory. Existing version
plus the same digest is a verified, non-mutating success; different content is a
conflict. Concurrent changes use the SDK's ``parent_commit`` condition. An
uncertain commit response triggers a read and verification, never an automatic
second mutation. If verification is unavailable, ``IncompletePublicationError``
asks the caller to rerun and reconcile. An unrelated competing commit requires an
explicit retry. Service authorization failures remain authorization failures.

A receipt contains the exact commit, repository, version, digest and size.
Downloads require that receipt and verify remote sizes, the archive digest,
manifest, file inventory and approved model state before exposing local output.
The destination must be new. An idempotent upload retry may return a newer exact
commit containing the same bytes; it does not promise the original creation
commit. Owners can still change repository state outside MEGaNorm, so retain
exact receipts.

``BundleLimits`` bounds declared remote sizes before transfer. Anonymous HTTPS
reads pin the commit and enforce the declared byte budget before every local
write, including an overflow probe. Encoded responses are rejected. Descriptors
are additionally limited to 64 KiB. Partial downloads and private working files
are removed on failure. ``Share.fetch`` adds a verified persistent offline cache above this transport.

SDK uploads run in an isolated Python worker. Credentials enter through a private
stdin pipe, never command-line arguments; only a sanitized status is returned.
The worker uses buffered HTTP LFS transfers, verifies ignore flags before the
conditional commit, and blocks credentials sent outside the HTTPS Hub origin.
Transfer logging is disabled inside that worker so signed storage URLs do not
appear in application logs. The application's SDK client factory and logging
configuration remain unchanged. This adds process startup overhead and requires
an ordinary Python installation with subprocess support. Requests have a
60-second timeout; an upload worker has a ten-minute limit. An expired upload
still requires reconciliation because remote success may be uncertain.

Archival linkage
----------------

``read_descriptor(repo_id, version, revision=None)`` resolves the current branch
once, or uses a supplied full 40-character commit. It returns ``None`` when no
linkage exists. ``write_descriptor(document, metadata_reviewed=True)`` stores a
separate ``releases/<version>/release.json``. It checks both the referenced
payload commit and the current version before writing. Identical linkage may be
retried; different linkage cannot replace an existing descriptor.

``HubDescriptor`` contains schema version 1, repository, version, payload commit,
bundle digest and a strict ``ZenodoReference``. ``DescriptorReceipt`` adds the
commit containing that document. The descriptor excludes its own commit to avoid
a circular identity. These methods validate structure and Hugging Face bytes;
the publication coordinator independently confirms that the Zenodo record
is published and has the intended access policy. Do not use an invented
DOI to exercise this method on a live repository.

Testing
-------

Local tests require the sharing extra and do not access the service:

.. code-block:: bash

   python -m pytest tests/sharing/test_huggingface.py \
     tests/sharing/test_huggingface_security.py \
     tests/sharing/test_huggingface_live.py -q

The live test requires an existing dedicated public repository, a write-capable
credential in the normal SDK store or ``HF_TOKEN``, and a separate read-only token
in ``MEGANORM_HF_READ_TOKEN``. Configure credentials locally; do not paste them
into reports or chat. Set the repository and opt-in flag explicitly:

.. code-block:: bash

   export MEGANORM_HF_TEST_REPO='your-namespace/meganorm-synthetic-test'
   MEGANORM_HF_LIVE=1 python -m pytest \
     tests/sharing/test_huggingface_live.py -q -s

That command authorizes synthetic uploads to the named repository. It fits a
small HBR fixture, checks read-only denial before any write, uploads two unique
versions, verifies retries and conflicting-version rejection, and compares the
downloaded bytes. The printed receipts and ``live-receipts.json`` in pytest's
temporary output identify the artifacts. It creates no Zenodo records or
completion descriptor and performs no cleanup of remote versions. Review and
remove the dedicated test repository manually if appropriate. Ordinary CI leaves
this test skipped.

Provider references
-------------------

The implementation follows the official
`HfApi reference <https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api>`_
for write authorization and conditional commits, and the
`download guide <https://huggingface.co/docs/huggingface_hub/en/guides/download>`_
for exact revisions. Installed SDK source was also inspected for commit retry
behavior, repository ignore flags, HTTP LFS verification and transfer logging.

Zenodo archival transport
--------------------------

``meganorm.sharing.zenodo.ZenodoTransport`` uses Python's standard-library HTTP
client and the documented deposition API; no additional client dependency is
needed. It defaults to ``environment="sandbox"`` and reads
``ZENODO_SANDBOX_TOKEN``. Selecting ``environment="production"`` explicitly uses
``ZENODO_TOKEN`` instead. Tokens never belong in metadata, notebooks, URLs or
receipt files. Public record reads and downloads use no credential.

A publisher must have both ``deposit:write`` and ``deposit:actions`` permissions.
The service authorizes every operation. The transport accepts only explicitly
open records and refuses restricted, embargoed, closed or ambiguous access
states. It never changes a restricted record into an open one. Metadata in the
bundle must be reviewed before preparing a draft. Supported explicit license
mappings are ``CC-BY-4.0``, ``CC-BY-SA-4.0``, ``CC0-1.0``, ``MIT``,
``Apache-2.0`` and ``BSD-3-Clause``; unknown licenses fail before any write.

.. code-block:: python

   from meganorm.sharing.zenodo import ZenodoTransport

   archive = ZenodoTransport()  # sandbox, with credentials supplied locally
   draft = archive.prepare_draft(bundle.path, metadata_reviewed=True)
   # Save draft.model_dump(mode="json") durably before the next operation.
   archive.upload_bundle(draft, bundle.path)
   record = archive.publish(draft)
   downloaded = archive.download_bundle(
       record.reference,
       expected_sha256=bundle.bundle_sha256,
       output_dir="zenodo-download",
   )

The returned ``ZenodoDraft`` carries the provider's reserved version DOI,
record ID and resource links. ``ZenodoRecord`` identifies the exact public
version. A concept DOI cannot substitute for a version DOI. Read an existing
version with ``get_record(record.reference)``; this reads its metadata and
inventory, while ``download_bundle`` checks actual bytes and deep bundle
validity. The externally supplied SHA-256 must match the metadata, downloaded
bytes and restored manifest identity. The provider's MD5 is also checked; it
does not replace the pinned SHA-256. Downloads are bounded and only exposed in
a new output directory after validation. Provider links must remain on the
chosen HTTPS origin; redirects are refused, including future CDN redirects.

For a second version, export the bundle with its new version first, then call
``prepare_draft(second.path, previous=record.reference, metadata_reviewed=True)``.
The transport follows the provider's new-version link, verifies the inherited
bundle before changing metadata or removing that inherited file, and uploads
only the privately staged validated archive. Additional or unrelated files
block the operation. The published previous version is never edited or deleted.
The model ID, version, digest and byte count are stored in a small structured
identity in Zenodo's approved ``notes`` field. Title, description, authors and
license come from the reviewed bundle; the complete metadata remains in the
archive. Cross-provider linkage and durable orchestration belong to Stage 7.

Recovery and concurrency
~~~~~~~~~~~~~~~~~~~~~~~~

This low-level interface requires **one serialized writer per archive**. Zenodo's
documented deposition interface provides no conditional write or idempotency
key. It cannot protect against another application editing a draft between
verification and mutation. Do not share a working draft with another writer.
The Stage 7 coordinator will supply the durable journal and local operation locks.

* Persist operation intent before a mutation and save returned IDs immediately.
  No search by title or model ID is used as proof of a unique existing release.
* Recover an existing draft with ``prepare_draft(..., draft_id="123", ...)``.
  For an inherited new-version draft also pass the original ``previous``
  reference. Same version and digest is idempotent at that known ID; conflicting
  identity or metadata fails. Starting a fresh create without a known ID is a
  new archive, not a global duplicate check.
* If the initial create response is lost, recover the deposition ID in the
  sandbox account before retrying. The current client blocks a second create
  after uncertainty. If a new-version action is uncertain and its link cannot
  be read, recover that draft's ID; do not repeat the action blindly.
* An uncertain upload, inherited-file deletion or metadata update triggers a
  read of the known draft. A matching complete result is success; otherwise
  stop and inspect the state. No failed mutation is automatically repeated.
* Publication checks the remote file and metadata before sending one request.
  A ``202 Accepted`` response does not establish completion. Publication must
  be visible as the exact public record with matching bytes. On
  ``IncompletePublicationError``, poll ``publish(draft, reconcile_only=True)``.
  After restarting Python, preserve this reconciliation-only mode from the
  durable operation record. Never restart a publish as a fresh attempt merely
  because the previous response was lost.

The transport retains an uncertain publish guard in memory. It performs no
rollback and never deletes a published archive. A transport receipt is not a
completed Hugging Face plus Zenodo release.

Opt-in sandbox acceptance
~~~~~~~~~~~~~~~~~~~~~~~~~

Local tests simulate only the HTTP boundary and use real exported synthetic
BLR bundles. They cover versioning, exact bytes, permissions, ambiguous responses,
public-only access, link validation, limits and credential/path redaction.
The live acceptance test is separately opt-in and explicitly excluded by normal
CI. It creates **two public synthetic sandbox versions**, simulates a lost
publication response, verifies exact downloads and leaves the records intact.
Production is hard-coded out of that test.

Supply a sandbox token locally, an approved synthetic model ID, and a new
persistent output directory. Do not reuse a previous run's output directory:
its saved identities need reconciliation first.

.. code-block:: bash

   export MEGANORM_ZENODO_LIVE=1
   export MEGANORM_ZENODO_TEST_MODEL='your-namespace/synthetic-zenodo-test'
   export MEGANORM_ZENODO_TEST_OUTPUT='/absolute/path/new-zenodo-test-run'
   # Set ZENODO_SANDBOX_TOKEN through your local credential mechanism.
   python -m pytest tests/sharing/test_zenodo_live.py -q -s

The output directory retains ``receipts.json`` with operation intent and public
IDs, never credentials. Publication is permanent for this workflow; no automatic
cleanup runs. Sandbox acceptance has not yet been executed for this patch.

API basis
~~~~~~~~~

The `Zenodo developer documentation <https://developers.zenodo.org/>`_ was checked
on 29 November 2026 for required metadata, DOI reservation, bucket uploads,
new-version inheritance, provider-returned ``latest_draft`` links, file deletion,
publication's ``202`` response and exact-record retrieval. Live acceptance is
still required to confirm these operations against the configured sandbox.

Recovered drafts and public records are checked for additional depositor-controlled
metadata. Nonempty unreviewed keywords, contributors, identifiers or custom
fields are rejected, including on inherited drafts. Known generated fields
(DOI reservation, publication date, publisher and version relations) are validated
separately. Absent or null optional creator details are equivalent; nonempty
unreviewed affiliations or identifiers are not. Public license objects and
resource types are normalized before comparison with the reviewed bundle.

Exact-ID recovery never creates a new version or returns a different supplied ID.
When a create returns an ID but subsequent validation fails, the sanitized error
retains that ID for recovery. Definitive permission denials do not set an
uncertain-operation guard; transport timeouts do. Interrupted response bodies
raise an availability error, while digest, inventory and byte-limit failures
remain integrity errors. Each public download verifies the same fetched record
representation that supplied its exact content link.

Known follow-ups: the final local copy becomes visible before that copy is
complete, so await successful return before reading it and use a new output
directory if a process stopped during copying. Atomic final-output visibility
and deriving the User-Agent version automatically are deferred improvements.

Coordinated publication and recovery
------------------------------------

``Share.push`` stages validated immutable bytes, checks Hub write permission,
checks the archive account's model/version history, and claims a conditional
repository-wide ``meganorm-publication.json`` intent before archival mutation.
The local bounded journal contains only exact identity and provider references.
A per-model process lock protects local state; conditional remote intent updates
protect cooperating writers on different machines. Neither credentials nor
participant tables are journaled.

The payload is committed, its exact URL is added to Zenodo's approved
``isIdenticalTo`` metadata, and the identical archive is uploaded and published.
Only then is ``releases/<version>/release.json`` written and verified. A separate
immutable ``releases/<version>/receipt.json`` pins that exact descriptor commit,
so later commits and lost journals do not change the returned release identity.
The completed intent retains the latest archive family reference for each
environment; changing accounts cannot silently start a second family. Archive
metadata and existing payload conflicts are checked before claiming the remote
intent. A final small intent commit records completion. Retain both the bundle and state
throughout recovery. The coordinator does not remove or silently expire locks
belonging to an unfinished remote publication.

.. list-table:: Failure and recovery behavior
   :header-rows: 1
   :widths: 35 65

   * - Condition
     - Behavior
   * - Same version and digest already complete
     - Verify both providers and return the completed receipt without archive mutation.
   * - Same version with different bytes
     - Reject; use a new version after reviewing the new model.
   * - Interrupted create response
     - Reconcile the account's exact identity; never automatically create a second draft.
   * - Lost journal after draft creation
     - Block new creation; recover the exact ``draft_id``, including an inherited new-version draft.
   * - Lost journal before any draft was started
     - Use ``recover_reserved=True`` to conditionally reclaim the observed reservation; stale writers cannot advance it.
   * - Definite permission denial before create/publish
     - Retain a retryable phase; correct permissions and retry the same bundle.
   * - Ambiguous publish response
     - Read and reconcile publication; never blindly repeat the publish request.
   * - Payload or archive uploaded, descriptor missing
     - Verify existing bytes and continue to descriptor completion.
   * - Later version of an existing model
     - Require the prior exact archive reference through ``previous``.

These protections apply to clients honoring the coordinator protocol. Owners
can still edit provider state outside MEGaNorm. A permanently unavailable or
ambiguous provider state may require manual account inspection; the coordinator
does not guess that a failed response implies no side effect.

Verified cache
--------------

``Share.fetch`` resolves an exact completed release or version DOI and validates
identity, size, digest, inventory and supported state. It writes into a private
temporary directory and promotes a complete entry atomically under a digest lock.
Per-request receipts pin source identity; offline access verifies receipt and
bytes without constructing network clients. Publication/cache locking uses the
optional ``filelock`` dependency. A damaged receipt or bundle fails closed. State reads reject special files and
bound actual bytes. A new source reference is verified against its own remote
bytes before its first receipt is written, even when the digest is already cached.
Exact receipt matching includes the descriptor commit.

Only an availability failure permits fallback to the exact archive linked by a
completed receipt/descriptor. Authorization denial, changed bytes, another model
or version, and inconsistent linkage are errors. ``Share.load(fetched)`` checks
the lock receipt again and carries the exact source into adaptation lineage.

Local checks for the public workflow:

.. code-block:: bash

   python -m pytest tests/sharing/test_share.py \
     tests/sharing/test_publication.py tests/sharing/test_cache.py -q

The rewritten notebook also exercises HBR fitting through MEGaNorm, two-feature
prediction, calibration, extension, and optional child publication. Offline
provider doubles validate the complete workflow without publishing. The live
Hub, Zenodo sandbox and combined cross-provider acceptance gates remain pending;
local results must not be presented as live-service certification.
