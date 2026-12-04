# epoch-inspect-kit

Inspect code that more than one Epoch eval uses.

Evals install it by git URL from [epoch-inspect-kit-public](https://github.com/epoch-research/epoch-inspect-kit-public), pinned to a full commit SHA of that repo.

## Development

Work happens in the private `epoch-inspect-kit` repo. Each push to its `main` is published as one commit on `main` of `epoch-inspect-kit-public`, holding the same files without the internal-only paths listed in `.github/scripts/publish.sh`.

Everything merged to `main` becomes public, and so does the subject line of the commit that lands there. Keep private data, internal links and credentials out of both. Branches, pull requests and issues stay private.

The public repo is read-only: the next publish replaces any change made there.
