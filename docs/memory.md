# Memory

LocaLM can remember facts about you, such as your name, your projects and what you prefer, and use them in later chats. The facts are
stored only on your computer.

Memory is a plugin and is off until you install it. It also needs the session mode `log` or `full`, because the default `privacy`
mode saves nothing.

If you do not see a setting named here, choose **Advanced** at the top of the Settings page.

## Turn it on

1. Open **Plugins** and install **memory**. Or in a terminal:

   ```bash
   localm plugin install memory
   ```

2. Set **Settings > Privacy & data > What is kept** to **Keep a log** or **Keep everything**. Or in a terminal:

   ```bash
   localm config mode full
   ```

   This also saves your chats and a log of requests from other programs. [Privacy](privacy.md#1-session-modes) explains the modes.
   With only **Saved from chats** set, LocaLM remembers and learns too, but it keeps no log of other programs and learns
   nothing from them.

3. Recommended: install the small model that compares meanings. Without it, memory mostly finds a fact only if your message shares
   a word with it. This model understands English only. Facts in German, French or Spanish are found by a shared word. A long
   word also counts when it begins or ends with the other one.

   ```bash
   localm setup-embeddings
   ```

## Tell it something

- Type `/remember I use metric units` in the chat.
- Or start a message with "Remember that I use metric units." End each fact with a full stop; up to 8 fit in one message. This works
  in English, German, French and Spanish. The reply shows what was saved. You can also
  say it first: "I use metric units. Remember that."
- Or in a terminal: `localm memory add "I use metric units"`.

In the chat and in `localm run` you can also ask in your own words: "my exam is on the 14th, keep that in mind for me". LocaLM then asks
the model before it answers. It recognizes most of these requests, not all of them, and small models recognize fewer. "Remember that"
saves what you said just before, or the answer to it, up to 2,000 characters. No model is asked for this.

In the chat, the reply shows what was saved. If something is wrong or missing, open the window with `/memory` and change, delete or
add it. `localm run` does not show it; `localm memory list` does. With `--no-server` nothing is remembered.

The same fact is not stored twice.

## See and change what it knows

Type `/memory` in the chat. A window shows each fact with a line below it: whether you typed it or LocaLM learned it, and since when.

- **Add** opens a box for a new one. **Edit** changes one, and saves only that one. If you close the window with text you have not saved,
  it asks first.
- **Delete** deletes at once, with its earlier wordings. **Undo** brings it back as it was, until you close the window.
- **Earlier** in the line below a fact shows what it said before LocaLM learned something else, for example that you lived in Berlin.
  The model gets both when there is room. If the earlier one still holds, press **Both are true**: it becomes a fact of its own. What you say later about
  one of the two then stands beside them until you delete one.
- In privacy mode you can only delete. The window asks first, because this cannot be undone.

A reply that used remembered facts shows how many. Point at the mark to read them, or click it to open the window.

In a terminal:

```bash
localm memory list                # all facts with their ids and earlier wordings
localm memory show ID             # one fact in full
localm memory add "TEXT"          # save a fact
localm memory forget ID           # delete a fact for good
localm memory forgotten           # facts LocaLM dropped by itself
localm memory restore ID          # bring one of those back
localm memory corrections         # suggested changes waiting for you
localm memory accept ID           # apply a suggested change
localm memory reject ID           # keep the fact as it is
localm memory clear               # delete everything
```

The [command reference](cli.md#localm-memory) lists the options. These commands work without the plugin too; the plugin adds the
automatic part in chats. Programs can use the [memory routes](server-api.md) of the HTTP API.

## How it learns by itself

After a reply, at most every 15 minutes, the model reads what was added to the session logs since the last time and stores new facts.
It also stores one line about each session, such as "Debugged a flaky upload test". Chats from before LocaLM 0.3.7, and what you say
while **Memory** or **Grow memory automatically** is off, are not read by themselves later.

When only your chats are kept (**Saved from chats**), it reads your saved chats and the logs of the terminal and the coder instead.
**More** at the top of `/memory` says what it learns from at the moment, or why it learns nothing.

The logs contain your chats, your coding sessions and requests from other programs, also those of other API keys. Each memory reads
only the lines of its own key. Yours also reads the lines that name no key: those sent without a key, with an `admin` key or a key
set to **My memory**, and those logged before LocaLM 0.3.8.

- It keeps only what you said about yourself and about people close to you, in the language you write in. What you only asked about, or
  what only the reply said, is not kept. This works by word rules for English, German, French and Spanish.
- It can get things wrong, so check `/memory` now and then. Text you paste without quotation marks can be taken for your own words, and
  a joke for the truth. Very small models, with about 1 billion parameters or less, get facts wrong much more often.
- A text you want corrected, translated or summarised is not learned from, even if you wrote it yourself.
- A fact you delete is not learned again from the same words. When you say it again, it is new.
- When you say something else later, a fact it learned by itself gets the new sentence, and the old one stays under **Earlier**. If the
  model does not see that both are about the same thing, they stand side by side. A fact it once learned in another language can stay beside the new one; delete the old
  one then.
- When you say something again in other words, it usually stays one fact, and the other wording stands under **Earlier**, also below a fact you
  typed. If the model does not see it, or a name or number is new, a second fact or a suggestion can come of it.
- It does not change a fact you typed, and removes one only when memory is full (see [Limits](#limits)). If it finds a contradiction, or
  you say that a fact no longer holds, the fact stands first in `/memory`, with the old and the new text. Choose **Change**, **Leave as
  it is** or **Edit it myself**. A suggestion you turned down is not shown again in the same words.
- It learns with temperature 0: the temperature you set counts for your chats, not for learning.
- To start it at once, press **Learn from conversations now** in `/memory`. This reads what is new in the chat on the screen, a long one
  part by part until you press **Stop** or close the window. If nothing is new, it asks whether to read everything once more. Facts you deleted can come back
  then.
- To run it on a schedule, install the Jobs plugin and add a [job](jobs.md):

  ```bash
  localm job add remember --memory --every 21600    # every 6 hours
  ```

To stop the automatic part, turn off **Grow memory automatically** in **Settings > Privacy & data**. The button and the job still work, and
read what you say meanwhile.

## How it picks facts for a reply

Before each reply, LocaLM compares your last messages with the stored facts, also the end of a long message. Up to 6 facts are
injected into the prompt. If nothing fits, nothing is added. Without the model for meanings, a question about yourself, such as "What is
my name?", can still add up to 2 facts you typed.

Together the facts can take at least 1,200 characters, and more when your message clearly matches them and the context window is
large enough. Of a longer fact that does not fit, the model gets its beginning and the sentences that match your message. A line
under the reply then says how much it got: something important, such as an exception, can be in the rest.

A closer match counts most, then a newer fact, then a more important one. The facts are given to the model as information, not as
instructions. The coding agent does not get them.

To stop using facts without deleting them, press **parameters** below the message box and turn off **Memory**. It is the same
setting as **Memory recall** in Settings. This also stops the automatic learning and "remember that" requests.

### If the model for meanings is missing

Memory then matches words. What happens next depends on [Network access](network.md):

| Network access | Missing model |
|---|---|
| allow | Downloaded when memory first needs it. If you have not chosen a model and another suitable one is installed, it is not downloaded; choose one or press **Download**. |
| ask (default) | Not downloaded. `/memory` offers it, or first the Knowledge plugin it comes with. It offers nothing after **Not now**, or when all your memories are in German, French or Spanish. You can stop the download and continue it later. `localm setup-embeddings` always works. |
| off | Not downloaded. The button and the command work only if `net_allow_model_downloads` is on. |

Facts you stored earlier are prepared for the new model in the background.

## Limits

- Memory holds at most 256 records. Once it holds 256 records, `add` and `/remember` refuse new facts.
  If it already holds more, you can still edit it, but not add to it.
- One fact can have at most 20,000 characters, for example a contract or a recipe. A longer one is not saved, and LocaLM tells you its
  length. For longer texts use Knowledge.
- The earlier wordings of one fact have room for about 2,000 characters. When it is used up, the new sentence becomes a fact of its own.
- What LocaLM learns by itself has at most 500 characters: a longer fact is left out, and a longer summary of a chat is cut.
- Of a fact with more than 500 characters the model often gets only the parts that fit your message. The mark under the reply says how much
  of it the model got.
- Learning never changes or deletes a fact with more than 500 characters. One that you typed is the last to be dropped to make room.
- LocaLM 0.3.6 and older show only the beginning of such a fact, with `[...]` at the end. The rest is kept and is back after an update. If you
  change the beginning in 0.3.6, the change counts and the rest is lost there.
- When automatic learning goes over the limit, the weakest facts are dropped. This can include facts you typed and have not used for a
  long time.
- Facts it learned by itself are also dropped when they were not used for a long time, even if memory is not full.
- Dropped facts go to an archive that keeps the newest 1,000 entries. So does the old text of a correction you accept.
  `localm memory forgotten` lists them, and `localm memory restore ID` brings one back.
- LocaLM 0.3.8 and older keep the earlier wordings but do not show them. If they learn or change something there, the text on top is
  replaced as before.
- If the archive cannot be written, nothing is dropped. Memory then learns nothing new until it can be written again, and LocaLM
  says so.
- A fact you delete yourself is not in the archive.
- You, the owner, have one memory. Each other API key has its own, which learns only from chats with that key. For your own phone or
  second computer, choose **My memory** for its key in **Settings > Security > Keys & devices**: it then uses yours
  and adds to it, and whoever has the key can ask for what it holds.
- Only your own memory learns from your saved chats, never that of another key.
- Before LocaLM 0.3.8, the memory of a key could also learn from other people's chats. To delete what it remembered, press **Change** at
  the key, then **Delete what it remembered**. It only comes back if you or the holder of the key let LocaLM read old conversations
  once more.

## Privacy

| Session mode | Uses facts | Learns facts |
|---|---|---|
| **Keep nothing** (`privacy`, default) | No, unless you turn on **Allow memory recall in privacy mode** | No |
| **Keep a log** (`log`), **Keep everything** (`full`) | Yes, while **Memory** is on | Yes, while **Memory** and **Grow memory automatically** are on. From chats on the page only if **What is kept** keeps a log or everything. |

With **Allow memory recall in privacy mode**, facts are only read. Nothing is stored or updated. The setting covers your chats and
the coding agent's lessons. Turn off **Privacy-mode recall: chat** or **Privacy-mode recall: coder** to leave one out.

In privacy mode, `list`, `show`, `forgotten`, `forget` and `clear` still work in a terminal. `add`, `restore`, `accept` and `reject`
refuse, and `corrections` shows nothing. If you switch to privacy mode while memory is learning, it stops before the next step.

Which choice counts:

- Your own chats on the page and in `localm run`: **Saved from chats** if it is set, otherwise **What is kept**.
- The chat page with a [limited key](security.md): the more private of the two. `/remember` and the memory window follow the same
  choice as your own chats.
- Other programs, with your key or a limited one: the same as your own chats.
- A web page from another address, while no API key is set: it gets answers without memory, and nothing it sends is learned, until you
  name its address in [`cors_origins`](security.md#other-web-pages-in-your-browser).

A private chat of yours counts as private even on a server that runs in `log` or `full`. So does a chat of yours that is kept in one
tab only. With a limited key, only the server's own choices count.

An [MCP](mcp.md) program can read your memory with `memory_recall`, and write to it if you start the server with `--memory-write`. Both
are refused in privacy mode, even with recall allowed. `localm mcp --no-memory` hides them. If that program uses a cloud model, the
facts it reads go there too.

### Delete everything

```bash
localm memory clear
```

This deletes your facts, the archive and the suggestions, and checks that they are gone. It does not delete:

- saved chats and the session logs in `sessions/`. LocaLM does not learn from them again by itself, but the button in `/memory` can.
  Delete those files too if you want them gone.
- the memory of other API keys. It is in `memory/chat/` in the [data folder](data.md), next to yours, in files whose names do not show
  the key. To delete that of one key, press **Change** at the key in **Settings > Security > Keys & devices**. To delete the memory
  of all keys, run `localm memory clear`, stop LocaLM and delete `memory/`.

## The coding agent's memory

The [coding agent](coder.md) does not use the facts on this page. It has two things of its own: lessons from earlier sessions in a
project, and the project notes in `LOCALCODER.md`.
