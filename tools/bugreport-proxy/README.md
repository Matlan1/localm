# localm proxy (bug reports + issues + updates)

A tiny [Cloudflare Worker](https://workers.cloudflare.com/) that gives
localm users three account-less surfaces, each backed by a **server-side**
GitHub token - **without** a GitHub account and **without** shipping any token in
the app:

- **Report** a bug -> files a GitHub issue (`POST /`).
- **Track** the reports this install filed -> one issue's state
  (`GET /issues?number=N`; the Worker also serves a list at `GET /issues`,
  which the app does not use).
- **Update** -> latest release + streams the build zip (`GET /update`,
  `GET /update/download`).

The **issue token** (Issues:write) cannot read code; the **separate update token**
(Contents:read) cannot write. The shared secret gates the routes and is **required**
for the update routes (they serve release builds).

## Why a proxy instead of a token in the app

A GitHub token baked into the distributed app leaks the moment someone opens the
build. Even a fine-grained `Issues: write` token (which cannot read your code) can
still read **every** issue and spam the repo. So the token lives here, server-side:

- The app POSTs the user-reviewed report to this Worker.
- The Worker holds the token as an encrypted secret and creates the issue.
- The token can only file issues through this rate-limitable endpoint, and you
  rotate it here without re-shipping the app.

This keeps users account-less, which a baked-in token cannot do safely.

## Deploy (one time)

1. **Install wrangler** and log in:
   ```sh
   npm install -g wrangler
   wrangler login
   ```

2. **Create a fine-grained GitHub PAT** at
   <https://github.com/settings/personal-access-tokens/new>:
   - Resource owner: your account; Repository access: **Only select repositories ->
     the target repo** (e.g. `Matlan1/localm`).
   - Permissions: **Issues -> Read and write** (that is all; it cannot read code).
   - Copy the token (starts with `github_pat_...`).

3. **Set the repo** in `wrangler.toml` (`TARGET_REPO`), then **deploy**:
   ```sh
   cd tools/bugreport-proxy
   wrangler deploy
   ```
   Note the deployed URL, e.g. `https://localm-bugreport-proxy.<you>.workers.dev`.

4. **Set the secrets**:
   ```sh
   wrangler secret put GITHUB_TOKEN     # the Issues PAT (report + issues list)
   wrangler secret put SHARED_SECRET    # required for updates; recommended always
   ```
   Without `SHARED_SECRET` the issue routes accept a POST from anyone who finds the
   URL (they can only file issues, never read the repo, but could spam). The
   **update routes are disabled** until `SHARED_SECRET` is set.

   To enable updates, also mint a **second** fine-grained PAT - **Contents: Read**
   only, same repo - and set it separately:
   ```sh
   wrangler secret put UPDATE_GITHUB_TOKEN   # Contents:read PAT (releases / builds)
   ```
   Keeping the two tokens distinct means a leak of one does not grant the other, and
   neither can push or admin.

5. **That is it - localm already points at the Worker.** The Worker URL and the
   public client token ship as DEFAULTS in `localm/config.py` (`bugreport_upload_url`
   / `bugreport_upload_token`), so a fresh download works with **zero config**: the
   GUI shows **Report a bug**, **Feedback**, **Suggestion**, an **Issues** view, and the **Update** check, and the
   CLI has `localm issues` / `localm update`, out of the box. One Worker hosts all
   three surfaces, so those two defaults also drive the issues list and the updater
   (`update_url`/`update_token` fall back to them; set those only to host updates on a
   different Worker).

   The token is a PUBLIC, low-value client token (like a Sentry DSN), not a secret: it
   only gates the endpoint against drive-by spam and can never read the repo. If you
   redeploy to a different Worker or rotate `SHARED_SECRET`, update the two defaults in
   `localm/config.py` to match. To opt a build OUT of the hosted channel, set
   `bugreport_upload_url` to `""` in `config.json` (a report then just saves to a file /
   opens email). Emptying only the token leaves the channel on, and the Worker
   answers every request with 401.

## Spam / abuse control

- Set `SHARED_SECRET` so random scanners that find the URL cannot file issues.
- A request with a `type` (`feedback`, `suggestion`) is filed as that type, with the
  label `TYPE_LABELS` names for it (a type that is not listed is filed without a label). Create those labels on the target
  repo first: GitHub rejects an issue that names a missing label.
- A request without a `type` is a bug report and gets the label `bug`. Only a body with the structure a localm
  reporter writes is filed:
  - the in-app reporter: the `# localm bug report:` title line, then `## What I was
    doing`, `## What happened`, `## App state` followed by its `- Model:` line, and
    `## Environment` followed by its `- localm:` line (or by
    `(could not collect environment)`);
  - `scripts/report_issue.py` and `scripts/report_issue.ps1`: the title line, then
    `## What happened`, `## How it was filed` followed by its `- Filed via the
    standalone` line, and `## Environment` followed by a `- ` line;
  - `report-issue.sh`: a body of one line starting `Filed via the standalone curl reporter`.

  Installed clones keep sending these, so a change to a reporter's structure must keep
  the Worker accepting the old one. Anything else gets a 422 and is not filed; each one
  is counted by a `report held: not built by localm` line in the Workers logs.
- Issue creation is rate limited per client IP by the `RATE_LIMIT` binding in
  `wrangler.toml` (20 reports per 60 s). A limited request gets
  `429 { error, retry_after }`. Change the limit in `wrangler.toml`, not the
  dashboard, so `wrangler deploy` keeps it.
- Issues are created by the token's identity (with the GitHub App below, the app's
  bot account); you can label/triage/close as usual.

## Filing issues as a bot (GitHub App)

With a personal access token, every proxy-filed issue shows your account as its
author. With a GitHub App, it shows the app's bot account instead
(`<app-name>[bot]`), and the Worker uses short-lived installation tokens.

1. Create the app (GitHub -> Settings -> Developer settings -> GitHub Apps -> New
   GitHub App): any name and homepage URL, **Webhook -> Active off**, Repository
   permissions **Issues: Read and write** (nothing else), "Only on this account".
2. On the app's page, note the **App ID**, then **Generate a private key** (a
   `.pem` file downloads).
3. **Install App** -> only the target repository. The installation id is the
   number at the end of the installation's settings URL
   (`.../settings/installations/<id>`).
4. Set three Worker secrets (dashboard -> the Worker -> Settings -> Variables and
   Secrets, type Secret; or `wrangler secret put`):
   `GITHUB_APP_ID`, `GITHUB_APP_INSTALLATION_ID`, and `GITHUB_APP_PRIVATE_KEY`
   (the whole `.pem` file content).

With all three set, the issue routes use the app; a failed app token request
returns 502 and never falls back to `GITHUB_TOKEN`. Setting only some of the three
is refused as a misconfiguration. Once the app works, `GITHUB_TOKEN` can be deleted.

## Protocol

All routes accept `X-Localm-Token: <SHARED_SECRET>` (required where the secret is
set; mandatory for `/update*`). Failures return a 4xx/5xx `{ "error": "..." }` that
the app surfaces honestly (a failed action is never reported as success).

```
POST /  (alias: POST /report) { "title", "body" } -> 201 { ok, url, number }
                               422 { error, filed: false } when the body is not a
                               report built by localm (not filed, not echoed)
                               429 { error, retry_after } when the client IP is
                               rate limited
GET  /issues[?state=all|open|closed][&per_page=N] -> 200 { ok, issues: [...] }
GET  /issues?number=N                             -> 200 { ok, issue }
GET  /update[?client=V][&channel=prerelease]
                            -> 200 { ok, version, name, notes, published_at, prerelease,
                                     asset:{id,name,size}, signature }
                               (version null when there are no releases yet)
                               without client: nothing newer than the last release a
                               legacy updater can apply is offered (reply carries
                               legacy_ceiling); a client that names its version is
                               offered the newest release; when a newer release exists
                               above the legacy ceiling, the reply
                               carries newer_after (its tag) and the notes start with a
                               line saying a further update follows
GET  /update/releases       -> 200 { ok, releases: [{ version, name, published_at,
                               prerelease, notes, asset, signed }] }   (newest first)
GET  /update/release?version=V
                            -> 200 { ok, found, version, notes, published_at,
                               prerelease, asset, signature }   (found false: no such release)
GET  /update/download?id=N  -> 200 application/zip  (streams the release asset)
```

`/update/releases` and `/update/release` serve `localm update --list` / `--to`. Both
take `?channel=prerelease` like `/update`, list only app releases (never a draft),
and `/update/release` serves the release's `*.envelope` asset as its signature when
it has one, else its `*.sig`. A client that meets a 404 on them tells the user the
proxy needs redeploying.

`/issues` items are trimmed to `{number, title, state, created_at, closed_at,
html_url, labels}` and PR entries are filtered out. `/update*` use the separate
Contents:read token and require `SHARED_SECRET`: 503 when the Worker has none, 401 for a
wrong header, 500 when the update token or the repository is not configured. `POST /` also
answers 401 without the token, 400 for invalid JSON or an empty body, and 502 when GitHub
rejects the issue; `POST /report` is the same route.

## Releases (for the updater)

The updater offers a build when the latest **GitHub Release** tag is newer than the
running `VERSION`, and verifies the shipped `.sig` (a signature envelope from 0.3.1 on;
the 0.3.0 `.sig` is a bare signature for 0.2.0 clients) against the
key set pinned in `localm/updater.py`, or a newer one an earlier update installed, before
applying. A version chosen with `localm update --to` is checked the same way; when its
signature does not verify it is installed only after the user confirms that exact build,
and it may be older than the running version. Releases are built, signed with the Ed25519 release key and published
by the maintainer's release tooling, which is not part of this repository.
`scripts/verify_release.py` checks a published build.

Testers' apps see it on their next check (a quiet startup check + a manual button);
applying is always their explicit action.

## Local smoke test

```sh
wrangler dev          # serves the Worker locally
curl -X POST http://localhost:8787 -H 'content-type: application/json' \
  -H 'x-localm-token: <SHARED_SECRET>' \
  -d '{"title":"proxy smoke test","body":"# localm bug report: smoke\n## What happened\nx\n## How it was filed\n- Filed via the standalone smoke test\n## Environment\n- OS: test"}'
```

## Unit test (no Cloudflare account needed)

The Worker's request handling (method gate, secret gate, validation, and the
GitHub call shape with `fetch` stubbed) is covered by
`tools/bugreport-proxy/worker.test.mjs`:

```sh
node --test tools/bugreport-proxy/worker.test.mjs
```

## Pictures and files

A bug report can carry up to 11 files: screenshots (PNG or JPEG) and text files (JSON, log, text,
Markdown, YAML or CSV, sent as `text/plain`), 4 MB each. localm takes 5 from the reporter and adds
the report's own parts (freeze lists, the log, the rest of a long text). The issue shows a picture and links a text
file (`- [workflow.json](link) (31 KB)`), never its contents. They need the `ATTACHMENTS`
R2 bucket, the `QUOTA` D1 database, `PUBLIC_BASE_URL` and `SHARED_SECRET`; without any of them, or
while the database cannot be read, the picture routes answer 503 and a report that names files
is refused with `filed: false` (a report without files is filed as always, and never touches D1
or R2).

### Setup, in this order, from the `tools/bugreport-proxy` folder

1. Create the bucket: `wrangler r2 bucket create localm-bugreport-attachments`
2. Create the database: `wrangler d1 create localm-bugreport-quota`, then uncomment the
   `[[d1_databases]]` block in `wrangler.toml` and put the id it printed in it.
3. Create the four tables: `wrangler d1 execute localm-bugreport-quota --remote --file=schema.sql`
   (the file is in this folder; without the tables every picture route answers 503). On a
   deployment that already runs an older Worker, run it again before the deploy: it only adds the
   tables that are missing (`daily` and `keys` are new), and every statement is safe to repeat.
4. Deploy: `wrangler deploy` (the bucket and the database must exist first; the deploy also
   creates the rate-limit bindings of `wrangler.toml`).

There is no picture secret to set: the Worker makes its own random key the first time it needs one
and keeps it in the `keys` table of the database. It signs the keys of uploads and of filed
pictures, so a key this Worker did not make costs no storage call and no counter. Deleting the
database makes the links of every filed picture stop working.

### Routes

- `GET /attachments` (secret): the limits and the status of the last retention sweep
  (`last_sweep`, `sweep_age_hours`). An older Worker answers 404 here.
- `POST /attachments` (secret): one raw file per request, with `Content-Length`,
  `X-Localm-Mime` (`image/png`, `image/jpeg` or `text/plain`), `X-Localm-Sha256` (hex) and
  `X-Localm-Name`. R2 verifies the digest, the Worker checks the picture signature and trailer or
  that a text file is UTF-8 without a NUL byte (422 otherwise), and the object is stored under
  `pending/<key>` (a text file with the content type `text/plain; charset=utf-8`), where the
  key is signed by the Worker. Charged to the `ATTACH_RATE_LIMIT` binding (120 per 60 s) once per
  started megabyte under the `att:<ip>` key, and once more per file when the report is filed (to `RATE_LIMIT` when that binding is missing).
- `POST /` with `attachments: [{key, name, mime, sha256}]`: a key that is not one of this Worker's
  upload keys is refused (422) before any storage or counter call; each pending key is claimed for this
  report (a key is used by one report only; the claim is a row in the `claims` table that lapses after
  10 minutes while the report is filed, and is kept for 4 days when the pending upload could not be
  deleted), each picture is copied to a fresh signed `a/<key>` object, a retention record `i/<id>` is
  written, the issue is filed with an `## Attached files` block appended (a picture as an image, a text
  file as one link line with its size, its name escaped for markdown), and the record gets the issue
  number.
  Once the issue exists, whatever GitHub's reply says, the pending uploads are deleted and their bytes
  are given back to the counters; a reply that is not JSON still answers 201 with `filed: true` and no
  number, and the sweep gives the record its number later. If GitHub refuses, this request's copies
  and record are deleted and the claims are given back, so the same uploads can be filed again.
- `GET` / `HEAD /a/<key>.<png|jpg|txt>` (no secret, supports `Range` and `If-None-Match`): serves only
  filed files, a text file always as `text/plain; charset=utf-8` whatever its name or content, with
  `nosniff` and a locked-down content security policy, cacheable for a day.
  `pending/` is never served. A key this Worker did not sign is a 404 with no storage or counter call;
  a key found missing is remembered for 10 minutes by the isolate; one caller asking for one picture
  more than the rate limit allows (the `view:<ip>:<key>` key, so many readers behind one proxy
  address are not throttled together) gets a 429, and so does one address asking for pictures more
  than 300 times a minute over all of them (the `VIEW_RATE_LIMIT` binding, key `viewall:<ip>`). A GET
  without `Range` is first looked up in the data centre's cache (`caches.default`): a hit, and a 304
  when its ETag matches `If-None-Match`, costs no R2 read and no view. A picture deleted from the
  bucket can stay in that cache for up to a day. Cloudflare documents the Cache API as
  working on custom domains; on a `workers.dev` address it may do nothing, so nothing here depends on
  it: the day's share of views below is what bounds the reads.

### The daily sweep and retention

A daily cron (`scheduled`) first does the cleanup that needs no GitHub call: every upload in
`pending/` older than a day, every `a/` object no record names older than 2 days, and every expired
claim, is deleted (R2 deletes up to 1000 keys per call); each step has its own error handling and a
step that fails is named in the status `error`, and a missing GitHub token does not stop it. The
bucket is listed by prefix and page by page (R2 may return fewer than 1000 objects a page when
metadata is asked for, so every loop follows `truncated`): `pending/` first, so abandoned uploads are
cleared whatever else the bucket holds, then the records `i/`, then `a/` from where the last run
stopped. A run reads at most 10 pages; the position in `a/` is kept in `sweep/state.json`, so a large
bucket is finished over several runs (`pass` in the status says `continues` or `complete`) and the
byte counters are reconciled when a pass completes. The orphan step judges an `a/` object only
against a complete record list, and is skipped, with an error in the status, when the records were not
read completely or any record names no pictures (so a listing without metadata deletes nothing).

Then it deletes a picture `GRACE_DAYS` (7) days after its issue closed. A reopened issue within the
grace keeps its pictures. A deleted issue ages out after 7 days of consecutive 404s; a run that cannot
see the repository, or where most lookups return 404, deletes nothing. A record whose issue number
could not be written is resolved after 2 days, at most 60 records a run (newest first, the window
moving on each day): the sweep reads the newest issues and gives the record the number of the issue
that links its pictures; when the issues read reach back to the record's age, or down to issue 1, and
none links them, the record and its pictures are deleted; when they do not reach back, or the list is
empty or cannot be read, the record is kept. Closed issues are read in up to 5 pages of 100 (the most
recently updated), which settles every record whose issue is among them without a lookup, and their
pictures are deleted before any single lookup is made. For the rest, at most 15 single issue lookups
run per sweep and which records get them rotates by day.

A run makes at most 44 subrequests (every R2, D1 and GitHub call counts), which fits the 50 a
Worker may make per invocation on the Workers Free plan; the bucket listing reads at most 10 pages of
1000 objects, page by page. What does not fit is left to the next run (at most 50 records deleted per
run, the rest next day). The sweep writes `sweep/last.json`, which `GET /attachments` reports.
Deleted pictures are removed from the bucket; copies already cached by browsers, the data centre cache
(up to a day) or GitHub's image proxy can outlive that. To remove a picture at once, delete its object
from the bucket by hand (`wrangler r2 object delete localm-bugreport-attachments/a/<key>`).

Rollback caution: a Worker version without these routes cannot serve `/a/` links already filed.

### The picture quota (never above the R2 free tier)

R2 has no spending limit of its own, so the Worker refuses before it spends. Every R2 call a
picture route makes is reserved first in a D1 table by one atomic batch, and a reserve that would pass
a cap is refused: `POST /attachments` and a report that names pictures answer 507
`{reason: "quota"}`; a report without pictures is not touched. A month's caps (Worker variables
`QUOTA_CAP_*`, never accepted above the free tier): 4 GB stored, 1 GB of unfiled uploads, 400,000
Class A, 1,000,000 Class B for uploads and reports, 3,000,000 Class B for views (a lease of 20 reads at
a time). A day's share (`QUOTA_CAP_DAILY_CLASS_A`, `QUOTA_CAP_DAILY_CLASS_B_WRITES`,
`QUOTA_CAP_DAILY_VIEWS`, never above the month's cap): a fiftieth of the Class A cap (8,000
operations), a sixtieth of the Class B write cap (16,667 reads and writes) and a thirtieth of the view
cap (100,000 views), so one day of misuse, a replayed upload key included, cannot spend a month and
the rest of the month is still served.
Without the `QUOTA` binding, or when D1 fails, the picture routes answer 503 and store nothing.
`GET /attachments` reports `accepting` (false from 90% of the month's or the day's share) and the
sweep reconciles the stored bytes to what the bucket holds once a day. What the quota cannot stop:
Worker requests themselves (every view, cached or not, every refused upload and every unsigned key
is a request), Workers Logs ingestion (sampled at 5%), and R2 calls made by anything other than this
Worker; a budget alert on the account is the backstop for those.

### Plans and limits

The Worker is built for the free plans; the paid plan only raises the limits.

| | Workers Free | Workers Paid |
|---|---|---|
| Requests | 100,000 a day | 10 million a month included, then $0.30 per million |
| CPU time per request | 10 ms | 30 million ms a month included |
| Subrequests (R2, D1, GitHub calls) per invocation | 50 | 10,000 |
| D1 rows written | 100,000 a day | 50 million a month included |
| D1 queries per invocation (a batch counts as one) | 50 | 1,000 |

- D1 rows written, worst case: every reserve writes the month's row and the day's, and the three
  tables are `WITHOUT ROWID`, so a row write is one row and no index is written. A report with 5
  pictures writes at most 3 rows per Class A operation, a counter read 2, a view lease of 20 views 2.
  A day at its three shares is at most 8,000 x 3 + 16,667 x 2 + 5,000 x 2 rows plus those of the
  sweep, under 70,000 rows: under 70% of the 100,000 rows a day of D1 Free (a test adds this up from the
  statements). A month of days at their shares is at most 2.02 million rows, 4.0% of the 50 million
  the paid plan includes. A refused reserve writes no row.
- When D1 refuses (the free daily limit is passed; queries fail until 00:00 UTC): text reports are
  filed as always (they never touch D1); an upload or a report with pictures answers 503 and says it
  was not filed, so the app shows the problem and the person can send without the picture; a picture
  that is not in the data centre cache answers 503 with `Retry-After` until D1 is back.
- When Workers Free passes 100,000 requests a day, Cloudflare answers further requests with an error
  until 00:00 UTC, for every route of this Worker, bug reports and the update check included. The
  quota cannot prevent that because it counts R2 operations, not requests; on the free plan keep
  `QUOTA_CAP_DAILY_VIEWS` low (20,000 is plenty) and put a Cloudflare rate-limiting rule on the
  `/a/` path if the Worker has a zone. Someone who takes the shared secret out of the app can use up
  a day's uploads; text reports still arrive and it ends at 00:00 UTC.
- On Workers Paid, past the included requests the charge is $0.30 per million; a Workers spending
  limit (Cloudflare dashboard, Workers spend management) blocks new invocations at a threshold you
  set, and an email alert warns without blocking.
