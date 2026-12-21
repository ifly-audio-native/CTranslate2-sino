# Release checklist

## Before preparing a draft

- [ ] Set [VERSION](../VERSION) to the numeric project version. Run `python3 scripts/project_version.py --check-tag "$TAG"` with the planned tag. Use `CTranslate2-sino $TAG` for the release title.
- [ ] Update the release links, changelog, package examples and test report schema. Check the vendor wheel separately. After independent review, pin the new manifest digest under its own version in [verify_pair.py](../scripts/release/verify_pair.py).
- [ ] Confirm the repository, default branch, code owners and a review path for changes by a code owner. Check whether branch protection is available for the current visibility and plan.
- [ ] Check the [security policy](../SECURITY.md) and who receives confidential reports.
- [ ] Record the reviewed commit, its tree and the annotated tag target. Match them to the verified build inputs.
- [ ] Verify the test scope, device, model and input hashes for each reported result.
- [ ] Check the five backends, shared frontend and approved notices. Preserve the Hygon vendor payload and ship its separate LICENSE-NOTICE.md with the wheel.
- [ ] Prepare the release documents and a complete SHA256SUMS file with LF line endings. Run the offline verifier and record the checksum of the manifest independently.

## Before publishing

- [ ] Create a draft at the reviewed tag. Upload only the reviewed assets.
- [ ] Download the draft assets as an authorized maintainer into a new empty directory.
- [ ] Match SHA256SUMS to the independently recorded hash. Run bash scripts/release/verify-assets.sh on that directory.
- [ ] Match each downloaded wheel pair to its device results. Install the downloaded pairs and verify the JFK transcript on all five platforms.
- [ ] Confirm all checks and explicit publication approval before publishing.

## Before opening a private repository

- [ ] Obtain explicit approval for the visibility change. Review the repository history, tags, releases, attachments and Actions logs that will become public.
- [ ] Check the main branch rules and the review path for maintainer-authored changes. Authors cannot approve their own pull requests.
- [ ] Once public, enable and verify private vulnerability reporting, then verify the effective rules for main. Confirm that a contributor can reach the reporting form without filing an issue.
- [ ] Check the release and download links from a signed-out browser after the visibility change.

## After publishing

- [ ] Check the published release workflow, download links and documentation using an account with read access.
- [ ] Preserve the verified tag, hashes and evidence. Issue a new version for corrections.
