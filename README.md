# Blog site (GitHub Pages)

A minimal Jekyll site that uses the `minima` theme. GitHub Pages builds it natively, with no Actions workflow needed.

## Publish

1. Create a public repo, for example `agent-memory-notes`, or `<user>.github.io` for a user site.
2. Copy the contents of this folder to the root of that repo.
3. In `_config.yml`, set `baseurl`:
   - project site: `"/agent-memory-notes"`
   - user site: `""`
4. Open the repo's Settings → Pages and choose to deploy from the `main` branch, using the root folder.
5. To regenerate the Medium version with the real URLs, run this from the source repo:

   ```
   python blog/build_site.py --base-url https://<user>.github.io/<repo>
   ```

## Medium

You can publish on Medium in either of two ways:

- **Import:** at medium.com/p/import, paste the Pages post URL. Medium sets the canonical link for you.
- **Paste:** paste `compaction-index/medium.md` into the editor. Its tables are already converted to lists, and its images load from the Pages site.
