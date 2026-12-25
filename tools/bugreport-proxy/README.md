# Bug report and update server

A small [Cloudflare Worker](https://workers.cloudflare.com/) that LocaLM talks to for three things:

- It turns a bug report, feedback or a suggestion from the app into a GitHub issue. The sender needs no GitHub account.
- It tells the app whether that issue is open or closed.
- It tells the app about new releases and passes on the download.

The GitHub tokens stay on the server. LocaLM comes with the address of the project's own server. You need this page only if
you want to run your own.

- [Set it up](#set-it-up)
- [Pictures and files](#pictures-and-files)
- [Point LocaLM at it](#point-localm-at-it)
- [File issues as a bot](#file-issues-as-a-bot)
- [Limits against misuse](#limits-against-misuse)
- [Routes](#routes)
- [Cost](#cost)
- [Test it](#test-it)

## Set it up

You need a Cloudflare account, Node.js and a GitHub repository. Run the commands in `tools/bugreport-proxy`.

For pictures, the account also needs an R2 subscription, which you add in the Cloudflare dashboard. It is free up to the limits under
[Cost](#cost).

1. Install wrangler and log in:

   ```sh
   npm install -g wrangler
   wrangler login
   ```

2. On GitHub, create two [fine-grained tokens](https://github.com/settings/personal-access-tokens/new), each for your repository only:
   - one with **Issues: Read and write**, for the reports
   - one with **Contents: Read-only**, for updates. Leave it out if you do not offer updates.
3. In `wrangler.toml`, set `TARGET_REPO` to your repository and `PUBLIC_BASE_URL` to the address your Worker will have, for example
   `https://localm-bugreport-proxy.<you>.workers.dev`.
4. Create the storage bucket that `wrangler.toml` names. If you do not want pictures in reports, remove the `[[r2_buckets]]` block
   instead.

   ```sh
   wrangler r2 bucket create localm-bugreport-attachments
   ```

5. Deploy, then store the secrets:

   ```sh
   wrangler deploy
   wrangler secret put GITHUB_TOKEN           # the Issues token
   wrangler secret put SHARED_SECRET          # a long random text you make up
   wrangler secret put UPDATE_GITHUB_TOKEN    # the Contents token
   ```

6. Make sure the repository has the labels `bug`, `feedback` and `enhancement`, which the Worker puts on the issues.

Without `SHARED_SECRET`, anybody who finds the address can file issues, and the update and picture routes are off.

To add labels to every issue, set `ISSUE_LABELS` in `wrangler.toml` (separated by commas).

## Pictures and files

A report can carry screenshots (PNG or JPEG) and text files. This needs a database that counts the use of the storage. Without it,
reports with files are refused and all others work.

1. Create the database:

   ```sh
   wrangler d1 create localm-bugreport-quota
   ```

2. In `wrangler.toml`, remove the comment signs from the `[[d1_databases]]` block and enter the id the command printed.
3. Create the tables and deploy:

   ```sh
   wrangler d1 execute localm-bugreport-quota --remote --file=schema.sql
   wrangler deploy
   ```

After you update the Worker, run the `execute` command again before you deploy. It only adds what is missing.

- One report takes up to 11 files of 4 MB each. LocaLM lets the sender add 5 and uses the rest for its own logs.
- Everybody who has the link from the issue can open a file.
- Files are deleted 7 days after their issue is closed. A daily job does this. Uploads that never became a report go after a day.
- To delete one file yourself, run the command below. `KEY` is the last part of its link without `.png`, `.jpg` or `.txt`.
- A deleted file can stay in caches for a day or longer.

```sh
wrangler r2 object delete localm-bugreport-attachments/a/KEY --remote
```

Warning: do not delete the database. It holds the key for the links, and without it the links in all filed issues stop working.

## Point LocaLM at it

Set the address and your `SHARED_SECRET` in `config.json` in the data folder of each LocaLM:

```json
{
  "bugreport_upload_url": "https://localm-bugreport-proxy.<you>.workers.dev",
  "bugreport_upload_token": "YOUR_SHARED_SECRET"
}
```

Updates use the same two values, unless `update_url` and `update_token` are set. To turn the connection off, set
`bugreport_upload_url` to `""`.

If you ship LocaLM to others, the secret is readable in it. It only keeps random visitors out. It gives no access to the GitHub tokens.

## File issues as a bot

With a personal token, your account is the author of every issue. With a GitHub App, it is the app's bot account.

1. On GitHub, create an app (Settings > Developer settings > GitHub Apps). Turn the webhook off and give it only
   **Issues: Read and write**.
2. Note the **App ID** and generate a private key.
3. Install the app on the repository. The number at the end of the address of the installation page is the installation id.
4. Store three secrets with `wrangler secret put`: `GITHUB_APP_ID`, `GITHUB_APP_INSTALLATION_ID` and `GITHUB_APP_PRIVATE_KEY` (the
   whole content of the `.pem` file).

The Worker then no longer uses `GITHUB_TOKEN`, and you can delete that secret. If only some of the three are set, reports fail.

## Limits against misuse

- Each address can send 20 reports a minute. Change it under `[[ratelimits]]` in `wrangler.toml`.
- A bug report is filed only if it has the form that LocaLM or its `report-issue` scripts write. Others get a 422, and the log says
  `report held: not built by localm`.
- A request with a `type` (`feedback` or `suggestion`) is filed without that check.
- A title is cut at 200 characters, a report at 60,000.

## Routes

Send `X-Localm-Token: <SHARED_SECRET>` with every request except `GET /a/...`. Errors are JSON with an `error` text.

| Route | What it does |
|---|---|
| `POST /` or `/report` | Files an issue from `title`, `body` and optionally `type` and `attachments`. Returns `url` and `number`. |
| `GET /issues` | Lists issues. Optional: `state` (`open`, `closed`, `all`), `per_page` (up to 100). |
| `GET /issues?number=N` | One issue |
| `GET /update` | The newest release with its notes, file and signature |
| `GET /update/releases` | All releases, newest first |
| `GET /update/release?version=V` | One release; `found` is false if there is none |
| `GET /update/download?id=N` | The file of a release |
| `GET /attachments` | Limits, whether files are accepted, and the last run of the daily job |
| `POST /attachments` | Takes one file as the request body, with `X-Localm-Mime`, `X-Localm-Sha256` and `X-Localm-Name`. Returns the `key` for `attachments`. |
| `GET /a/KEY.png` (`.jpg`, `.txt`) | A file of a filed report |

The first three update routes take `channel=prerelease` to include prereleases. `GET /update` without `client=<version>` offers nothing
newer than v0.3.2, because the updater of older versions cannot install more. With a `client` older than 0.3.4 it offers nothing newer
than v0.3.6; from there the next update goes to the newest release.

| Code | Meaning |
|---|---|
| 400 | The request is not valid or empty |
| 401 | The token is missing or wrong |
| 411, 413, 415 | A file without `Content-Length`, too large, or of another type |
| 422 | The report or file was checked and refused |
| 429 | Too many requests; `retry_after` gives the seconds for a report or upload |
| 500 | A secret or setting is missing, or an unexpected error |
| 502 | GitHub or the storage refused |
| 503 | Updates or files are not set up, or the storage counter cannot be read |
| 507 | The storage limit is reached |

An update is a GitHub release with a file `localm-<version>.zip` and its signature `.sig`. LocaLM installs it only if the signature
matches a key it trusts, and it trusts the keys of this project. To offer your own builds, put your own keys into `localm/updater.py`.
A version chosen with `localm update --to` can also be installed without a valid signature, after a question.

## Cost

The Worker is made for Cloudflare's free plan. These limits of that plan matter
([Workers](https://developers.cloudflare.com/workers/platform/limits/), [D1](https://developers.cloudflare.com/d1/platform/pricing/),
[R2](https://developers.cloudflare.com/r2/pricing/)):

- 100,000 requests a day. After that all routes fail until midnight UTC, reports and update checks included.
- 100,000 rows written to the database a day.
- 10 GB of storage, one million write and ten million read operations a month. Beyond that, Cloudflare charges for the storage.

To stay below the storage limits, the Worker counts its own use and refuses files at these values. Reports without files are always
taken. You can lower them in `wrangler.toml`:

| Variable | Default |
|---|---|
| `QUOTA_CAP_BYTES` | 4 GB stored |
| `QUOTA_CAP_PENDING_BYTES` | 1 GB in uploads that are not filed yet |
| `QUOTA_CAP_CLASS_A` | 400,000 write operations a month |
| `QUOTA_CAP_CLASS_B_WRITES` | 1,000,000 read operations for uploads and reports a month |
| `QUOTA_CAP_CLASS_B_VIEWS` | 3,000,000 views a month |
| `QUOTA_CAP_DAILY_CLASS_A` | 8,000 a day |
| `QUOTA_CAP_DAILY_CLASS_B_WRITES` | 16,667 a day |
| `QUOTA_CAP_DAILY_VIEWS` | 100,000 a day; on the free plan 20,000 is enough |

The Worker cannot limit how many requests reach it. On a paid plan, set a budget alert in the Cloudflare dashboard.

## Test it

Run the Worker on your computer and send it a report. This files a real issue in `TARGET_REPO`.

1. `wrangler dev` does not see the stored secrets. Write them into a file `.env` in this folder, which Git ignores:

   ```sh
   GITHUB_TOKEN=YOUR_ISSUES_TOKEN
   SHARED_SECRET=YOUR_SHARED_SECRET
   ```

2. Start the Worker:

   ```sh
   wrangler dev
   ```

3. Send a report from a second terminal:

   ```sh
   curl -X POST http://localhost:8787 -H 'content-type: application/json' \
     -H 'x-localm-token: YOUR_SHARED_SECRET' \
     -d '{"title":"proxy smoke test","body":"# localm bug report: smoke\n## What happened\nx\n## How it was filed\n- Filed via the standalone smoke test\n## Environment\n- OS: test"}'
   ```

The unit tests need no Cloudflare account. Run them in the root of the repository:

```sh
node --test tools/bugreport-proxy/*.test.mjs
```
