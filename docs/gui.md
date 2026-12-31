# The web page

The web page is where you chat, manage models and change settings. Start it from the LocaLM launcher or in a terminal:

```bash
localm gui
```

It opens at <http://127.0.0.1:8642>, in your browser or in its own [app window](native-app.md#app-window-not-a-browser-tab).
[First steps](quickstart.md) shows how to get from here to a first answer.

## Find your way around

**Chat**, **Models**, **Plugins** and **Settings** are always in the sidebar. The other pages come from plugins. If one is
missing, install or enable its plugin on the **Plugins** page.

| Page | What you do there | More |
|---|---|---|
| **Chat** | Talk to a model | below |
| **Images**, **Music**, **Video** (group **Studio**) | Make media | [images](native-image.md), [music](native-music.md), [video](video.md) |
| **Coder**, **Browser** (group **Agent**) | Let a model work on your code, and watch the web browser it uses | [Coder](coder.md), [browser](network.md#the-browser-plugin) |
| **Knowledge** | Index documents to ask questions about | [Knowledge](rag.md) |
| **Jobs** | Run prompts on a schedule | [Scheduled jobs](jobs.md) |
| **Models** | Download, load and remove models | [Managing models](managing-models.md) |
| **Plugins** | Turn features on and off | [Plugins](using-plugins.md) |
| **Settings** | Everything else | below |

The bottom of the sidebar shows which model is loaded and how busy the computer is. There you can also switch or unload the
model, change between light and dark, and send feedback.

### Keyboard

| Key | What it does |
|---|---|
| Enter | Send the message |
| Shift+Enter | New line |
| `/` in an empty message box | List the commands |
| Ctrl+K (Cmd+K on a Mac) | Open the command palette: type to jump to a page, start a chat, export the chat or switch the theme |
| Ctrl+S (Cmd+S) | Save the open section, on the Settings page |

### See what is running

While something runs, such as a download or an image, a button with its name appears in the sidebar. Click it for the list
of operations. **Stop** ends one of them. A stopped download can be continued later.

## Chat

Choose a model in the sidebar and type. The first message waits until the model is loaded. If you choose another model, the
first one stays loaded when both fit in memory.

You can write the next message while a reply is still running. It is sent afterwards. When a chat gets long, **summarise** under the
message box shortens the older messages.

The list **Thinking** under the message box decides for this chat whether the model thinks before it answers. A new chat follows
**Settings > Model**. If a reply did not go as chosen, a line under it says so. While nothing
changes it comes only once: again after another choice, another model, or a reply that did go as chosen.

A small model can get stuck and write the same text again and again. LocaLM ends such a reply, and a line under it says so:

- While the model thinks, once the text stands there five times and fills 1,000 characters or more.
- In the answer, once its last 20,000 characters are one text over and over. A reply that reaches **Max tokens per reply** first
  (4,096 as delivered) ends there as always.

A number with a point or a bracket at the start of a line, as in a list, does not make a text new: lines that are the same but
for that number count as one text over and over. Numbers anywhere else in a line do make it new.

If the model was thinking, the button **Answer without thinking** asks once more without it. The first reply stays beside the
new one.

The search box above the chat list finds chats by title and text. Point at a chat to pin it or move it to a folder.

### Attach pictures, sound and documents

Use the paperclip. On a phone there is also a camera button.

- **Pictures and sound** need a model that can read them. If yours cannot, LocaLM uses an installed one that can and says
  so under the reply.
- **Documents** (PDF, Word, text, code, archives, up to 30 MB) are turned into text that the model reads before your
  question. The file is not stored. Its text is part of the chat.

For more than a few documents, use [Knowledge](rag.md).

### Change an answer

- **regenerate** writes a new reply and keeps the old one.
- **edit** puts your message back into the box. When you send it, the chat continues from there, and the earlier version is
  kept.
- The small arrows beside `1/2` on a message switch between the versions.

### Chat settings

Press **parameters** under the message box. Blank fields use the defaults from **Settings > Model**.

| Option | What it does |
|---|---|
| **Persona** | A saved system prompt with its sampling values. **save...** stores the current ones under a name. |
| **System prompt** | Instructions for this chat |
| **Temperature** | Lower is more precise, higher is more varied |
| **Web access** | The model may search the web and read pages. On unless **Network access** is off. |
| **Always use this model for this chat** | Even when a request needs something the model lacks |
| **Memory** | Remind the model of what it knows about you ([memory](memory.md)) |
| **Speak replies aloud** and **Voice** | See [voice](#voice) |
| **Knowledge** | Answer from a collection of your documents |
| **Advanced** | Top-p, top-k, repeat penalty, longest reply, seed, repetition and style, and a grammar for the output |

Some of these appear only while their plugin is active. Not all belong to one chat:

- **Memory** switches it for all chats and all browsers.
- **Web access**, **Speak replies aloud** and **Voice** count for all chats in this browser.
- **Knowledge** counts for all chats until you reload the page.

### Commands

Type `/` to see them all.

| Command | What it does |
|---|---|
| `/web QUESTION` | Search the web and answer with sources |
| `/generate-image PROMPT` | Make an image in the chat |
| `/generate-music STYLE` | Make a piece of music, 120 seconds without vocals |
| `/generate-video PROMPT` | Make a short video |
| `/remember FACT` | Save a fact to memory. Needs session mode `log` or `full`. |
| `/memory` | Show and edit what is remembered |
| `/persona NAME` | Use a saved persona |
| `/system` | Edit the system prompt |
| `/new`, `/clear` | Start a new chat, empty this one |
| `/rename TITLE`, `/pin`, `/folder NAME` | Name, pin or sort this chat |
| `/compact` | Shorten older messages |
| `/export` | Download the chat as Markdown |

The commands for pictures, music, video, the web and memory need their plugin.

### Search the web

Web search needs the Web plugin. Use `/web`, or just ask: while **Web access** is ticked, the model decides when to search.

By default you are asked before each search or page the model wants on its own. `/web` runs at once, because typing it is your
yes.

The first time, LocaLM names the services that would get your search words, and you can choose **Only Wikipedia**. Under each
search you see who answered. [Internet access](network.md) explains the services and how to turn the web off.

### Voice

- **Speak instead of typing:** install the Voice plugin and click the microphone, then click again to stop. The first use
  downloads a speech model. After that, your speech is turned into text on the computer that runs LocaLM.
- **Listen to a reply:** click the speaker on a message, or tick **Speak replies aloud**. This uses the voices of your browser.
  The Text-to-speech plugin adds more natural ones. They also run in your browser, after a download of about 330 MB.

Choose the voice for this browser under **parameters**. The default for all browsers is in **Settings > Plugins**.

### Preview a page or drawing

If a reply contains a complete HTML page or an SVG drawing, its code block has a **preview** button that shows it. The
preview runs separately from LocaLM and has no network access. You can turn it off in **Settings > Model**.

Pictures that a reply links from the web are not loaded unless you allow it. The setting is **Show remote images in
replies**, under **Settings > Server & network**. Formulas in LaTeX are shown as formulas.

### Are my chats saved?

Not by default. In privacy mode, a chat exists only in the open page and is gone after a reload. Use `/export` to keep one.

To save chats on this computer, set **Settings > Privacy & data > What is kept** to **Keep a log** or **Keep everything**. The chat
list then survives restarts, and other browsers that use the same key show it too. [Privacy](privacy.md) lists what each mode stores.

Chats saved earlier stay on disk when you switch back to privacy mode. The sidebar says how many there are.

## Coder

The Coder page runs an agent that reads and changes files in a project folder. Choose the folder, press **Start session**, and
describe the task. It asks before it changes a file or runs a command, unless you turn on **auto-approve**. See
[the coding agent](coder.md).

## Models

- **Find models** searches Hugging Face or CivitAI. A mark shows whether a file fits your graphics card.
- **Add a model** downloads by name or link, or adds a file you already have. **Quick start** lists small models to begin with.
- **My models** is your own list. Load, rename, inspect or remove models here.
- **Interrupted downloads** appears when a download did not finish. **Resume** continues it.

[Managing models](managing-models.md) explains each step.

## Images, Music and Video

Write a prompt and press **Generate**. If a model is missing, the page offers to download it. The built-in engine is downloaded
on first use.

- **Enhance prompt** lets the loaded chat model write a longer prompt from your short one.
- **Advanced** holds size, seed, steps and similar values. Blank means the default of the model.
- **History** keeps the results. Click one to download it, move it, or fill the form with its settings again. In privacy mode,
  new results are listed separately and removed when LocaLM stops, so download or move what you want to keep.
- The chat model is unloaded when the memory is needed, and loaded again afterwards. Turn off **reload chat model after
  generation** when you make many in a row.

Video is by far the slowest: a clip takes minutes to hours.

## Settings

Each card has its own save button. The search box finds a setting by name.

**Basic**, **Advanced** and **Custom** choose how much you see:

- **Basic** shows what most people need, with choices in words.
- **Advanced** shows everything.
- **Custom** shows what you pick. Press **Edit**, tick the settings, and press **Done**.

**Explanations** sets how much text stands under each setting: **Off**, **Short** or **Detailed**.

| Section | What is in it |
|---|---|
| **Model** | Context size, graphics card, the model at start, system prompt, temperature, thinking, tokens for Hugging Face and CivitAI, names and pictures in the chat |
| **Server & network** | Address and port, certificate, access from a phone, internet access, search services, restart and shut down |
| **Security** | The owner key, and keys for other people and devices |
| **Plugins** | Options of Coder, Knowledge, voice and other plugins |
| **Media** | Image, music and video, ComfyUI |
| **Privacy & data** | What is saved, memory, delete all chats |
| **System** | Language, theme, background, updates, diagnostics, logs, report a bug |

The page is available in English, German, Spanish and French. [Settings](settings.md) lists every setting.

Changes to the graphics card, context size and similar values count from the next load of the model. **Save and reload model**
loads it again at once.

## Use it from another device

By default only this computer can open the page. [Use LocaLM on your phone](phone.md) shows how to open it to your network, with a
key and an encrypted connection. Another browser asks for the key once.

To give somebody else access, create a key under **Settings > Security > Keys & devices** and tick what it may do. The page shows
it once, with a QR code. **Chat** is ticked at first; without it the key cannot chat. You can change that later with **Allow chat**,
**Block chat** and **Change** in the list of keys, and the device stays signed in. [Security](security.md) explains the rest.

A phone signed in with the owner key can send files to the computer under **Settings > System > Upload files** (Advanced view).
