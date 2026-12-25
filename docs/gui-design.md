# Design rules for the web page

A checklist for every change to the web page in `localm/plugins/gui/static/`. The page should look like one quiet, consistent app in
the dark and the light theme. The colours, styles and helpers below already exist, so a new element rarely needs new CSS.

When in doubt, copy the file picker (`app/picker.js`) or the settings page (`pages/settings.js`).

| File or folder | Contents |
|---|---|
| `index.html`, `style.css` | The page and all its styles |
| `app/` | The chat and coder pages, and shared modules such as the file picker, icons and themes |
| `pages/` | The other pages, such as models and settings |
| `localm/plugins/builtin/<name>/static/` | Pages that a plugin brings itself, such as Jobs |
| `app/i18n-en.js`, `i18n/*.json` | All texts, in English and in the translations |

Two things apply to every change:

- **Colours come from the tokens** at the top of `style.css`, for example `--bg`, `--bg-raised`, `--bg-input`, `--border`, `--text`,
  `--text-dim`, `--accent`, `--accent-soft`, `--green`, `--red` and `--yellow`. A fixed colour does not follow the theme. The only
  exception is the QR code for pairing, which must stay dark on white.
- **Texts come from the language files.** Add a new text to `app/i18n-en.js` and, with the same key, to every file in `i18n/`. Show
  it with `t()` or `data-i18n`. `npm test` fails if a key is missing.

## 1. Icons are SVG, not emoji

Use the icons in `app/icons.js`:

- In JavaScript: `iconEl("send", "cls")`.
- In HTML: `<span data-icon="send"></span>`. Call `hydrateIcons(root)` after you insert HTML.
- A new icon goes into `APP_ICONS`: a 24x24 `viewBox`, drawn with `stroke="currentColor"` so it follows the theme.

Buttons for actions have an icon. "New" and "Add" use the `plus` icon, not a `+` character. A small button that removes a chip or
tag may use a plain `x`.

The colour of an icon has one of two meanings. Do not mix them:

| Meaning | Where | Classes |
|---|---|---|
| Area of the app | Navigation | `.nav-ic`, with a colour rule for the icon name in `style.css` |
| Area of the app | Card and section heads | `.cat-ic` with `.cat-blue`, `-cyan`, `-green`, `-teal`, `-violet`, `-amber` or `-slate` |
| Kind of item | The icon at the start of a row | `.ic-model`, `-folder`, `-doc`, `-media`, `-audio`, `-video`, `-code`, `-plugin`, `-job` |

## 2. Rows react to the mouse and show which one is active

A plain list row looks like a row in the file picker:

```css
.thing:hover, .thing.active { background: var(--bg-input); }
.thing.active { box-shadow: inset 2px 0 0 var(--accent); }
```

Three places differ:

- The active row of a `.data-table` uses `--accent-soft` as background.
- The active entry of the main navigation also has text in `--accent` with weight 600.
- The sections of the settings page lie side by side, so the bar is below: `inset 0 -2px 0 var(--nav-cat)`, bold, without a
  background. Each section has its own colour.

A choice between views of one page, such as **Basic**, **Advanced** and **Custom**, is a group of joined buttons
(`.settings-views`).

## 3. Three kinds of buttons

| Class | Look | Use |
|---|---|---|
| `.btn-primary` | Filled with the accent colour | The one main action |
| `.btn-secondary` | Outline | Everything else |
| `.btn-danger` | Red outline, filled red under the mouse | Deleting and other actions that cannot be undone |

In a `.data-table`, use the compact buttons with the classes `.primary`, `.secondary`, `.warn` and `.danger`. `.warn` (yellow) is
for an action that the row needs, such as building a missing search index. A button without a class is only for the small remove
button of a chip.

## 4. Sections are cards with a head

A card has the background `--bg-raised`, a 1px border in `--border`, corners of 12px and enough padding. Its head is a `.card-head`:

- an icon in the colour of the area,
- a `.card-head-text` with an `<h3>` and, if it helps, one line in `.card-desc`,
- a line below.

Do not use a bare `<h3>`. Helper text below a label has the class `.sub`.

## 5. Input fields look the same everywhere

Background `--bg-input`, a 1px border in `--border`, corners of 8px, padding of about 8 to 10px, text of about 13.5px. A field in
focus has a border in `--accent`; the base rule in `style.css` does this for you. A search field gets its icon from the
`.picker-filter` shell.

## 6. A state is a pill

Show states such as "ok", "failed" or "running" as a `.job-state` pill: 11px text, round ends, a 1px border and a light background.
Do not use bare coloured text or a word in parentheses.

| Colour | Classes | Meaning |
|---|---|---|
| Green | `st-ok`, `st-done` | Finished |
| Red | `st-error`, `st-failed` | Failed |
| Yellow | `st-warn`, `st-skipped`, `st-stopped`, `st-interrupted`, `st-unknown` | Needs a look, or the result is not known |
| Accent | `st-running`, `on` | Active |
| Grey | `st-pending`, `st-paused`, and `.job-state` alone | Waiting or neutral |

Mix the background from the theme colour: `color-mix(in srgb, var(--green) 15%, transparent)`.

Use red only when something really failed. If the server stopped in the middle, the result is unknown: `st-interrupted`.

A conversation is the exception. There the coder's steps are lines of text, and a state is a few words at the end of the line in
`--red`, `--yellow` or `--text-dim`, for example "not run: outside the working folder". Several steps in a row fold into one line, which
still names what failed.

Only a question that waits for an answer is a box: `.confirm-card.ask`, built by `askCard()` in `app/coder.js`. It has a 2px bar in
`--accent` at the left, its title is a question ("Run this command?") with the pill "waiting for you", what it is about stands flat
below, and the main button names what will happen ("Run", "Apply change"). Once answered, the box goes and a line of text stays.

A notice that waits for nobody, such as a server the coder started or a job it set up, is a `.notice`, built by `newNotice()` in
`app/coder.js`: a small icon, a title, the facts beside it in `--text-dim`, small `.btn-secondary` buttons in the line, no frame. It
always says what is true now, so it reads its state again when something changes.

## 7. Empty lists say what to do next

An empty list shows an icon, one line and a hint. `emptyState(icon, text, hint)` in `app/icons.js` builds it. Never leave the area
blank.

## 8. Spacing and corners

Controls and rows use 8px, cards 12px, for spacing and for corners. Some older small controls have corners of 7px. Do not copy them.

## 9. Help texts say what a setting does

Say what the control does and what changes when you alter it. Leave out reasons, history and issue numbers.

The help of a setting is in two places: `help` in `localm/settings_schema.py`, and `settings.field.<key>.help` in the language files,
with the key in camel case (`settings.field.nCtxMax.help`). The page shows the text of the language file, so change both.

- **Length:** aim at 150 characters. More than 200 fails `tests/test_settings_help_budget.py`, for hidden settings too.
- **The most important thing first.** "Lowering this risks a crash" comes before the explanation of the number.
- **Name other settings by their label,** never by their place. The fields are in two columns, and settings can move. Words such as
  "above" and "below" fail the same test.
- **Do not explain why a control is shown.** Who sees it already knows.
- **Say shared things once,** in the text at the top of the section.

Reasons that are worth keeping go into the docs or the pull request, not into a code comment.

## 10. One word for one thing

`tests-js/page-words.json` says what each thing is, its word in English, German, Spanish and French, and the words not used for it.
`tests-js/page-words.test.mjs` finds an old word in a text of the page. If you add a new thing, add its word there first.

- **Write from what the thing does,** in each language on its own. Do not translate the English word for word: look at what happens
  after the click and say that.
- **A button says what you do, with a verb:** "Show models", "Save". Not a direction such as "To the models page".
- **Address:** German *Sie*, Spanish *tú*, French *vous*.
- **Quotation marks:** German „so“, Spanish «así», French « ainsi ». The name of another setting or button always stands in them, written
  exactly as on the page.
- **A known technical word** may stand once in brackets behind the new one, so that the settings search still finds it:
  "Änderungsstärke (Denoise)".
- **Whole sentences.** Do not put a sentence together from pieces, and do not fill in an English word. The order of the words is
  different in every language.
- **LocaLM** in a sentence, `localm` only in commands and paths.

Example values that stand in quotation marks, such as a word to type, go into `quoted` of `page-words.json`.

`tests-js/page-words-open.json` lists the older texts that still have an old word. You do not have to correct them, and a text that is on
the list never fails. A new use fails, and the message names the file, the key, the word and what to write instead. Correct the text then;
do not add it to the list. To take corrected texts out of the list:

    PAGE_WORDS_CLEAN=1 node --test tests-js/page-words.test.mjs
