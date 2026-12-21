# Release checklist

## Before preparing a draft

- [ ] Confirm the repository, the default branch and the review team. Configure private reporting and active CODEOWNERS entries before enforcing owner reviews.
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

## After publishing

- [ ] Check the published release workflow, public download links and documentation.
- [ ] Preserve the verified tag, hashes and evidence. Issue a new version for corrections.
