// SPDX-License-Identifier: AGPL-3.0-or-later
// Every audio and video player names the file it plays in data-download-name,
// which the Linux app window offers when the built-in controls download it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const NAME = "My song 50% \u00fc #1.flac";
const PATH_NAME = encodeURIComponent(NAME);
const settle = () => new Promise((r) => setTimeout(r, 60));

const ok = (body) => ({
  ok: true, status: 200, headers: { get: () => null },
  json: async () => body, text: async () => "",
  blob: async () => new Blob(["x"]),
});
const stream = (events) => {
  const bytes = new TextEncoder().encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""));
  let sent = false;
  return { ok: true, status: 200, body: { getReader: () => ({
    read: async () => (sent ? { done: true } : ((sent = true), { done: false, value: bytes })),
    cancel: async () => {}, releaseLock() {},
  }) } };
};

function stubBlobUrls(window) {
  let n = 0;
  window.URL.createObjectURL = () => `blob:test/${++n}`;
  window.URL.revokeObjectURL = () => {};
}

test("chat clip, audio and video players carry the file's name", async () => {
  const { window } = loadApp({ fetchImpl: async () => ok({}) });
  await settle();
  stubBlobUrls(window);
  const box = window.document.createElement("div");
  window.document.body.appendChild(box);
  window.addMessageRow(box, "user", "", {
    clips: [{ name: "talk.mp3", format: "mp3", data: "AAAA" }, { format: "wav", data: "BBBB" }],
    audio: [`/api/music/file/${PATH_NAME}`],
    video: [`/api/video/file/${PATH_NAME}`],
  });
  await settle();
  const names = [...box.querySelectorAll("audio, video")].map((p) => p.dataset.downloadName);
  assert.deepEqual(names, ["talk.mp3", "localm-audio.wav", NAME, NAME]);
});

for (const [api, run] of [["music", "runMusicJob"], ["video", "runVideoJob"]]) {
  test(`the ${api} page's result player carries the file's name`, async () => {
    const fetchImpl = async (url) => {
      const u = String(url);
      if (u.includes("/api/jobs/j1/events")) return stream([{ type: "end", status: "done", result: NAME }]);
      return ok({});
    };
    const { window } = loadAppWithPages({ fetchImpl });
    await settle();
    stubBlobUrls(window);
    runScript(window, `${run}(async () => "j1");`);
    await settle();
    await settle();
    const player = window.document.querySelector(`#${api}-result audio, #${api}-result video`);
    assert.ok(player, "a result player was drawn");
    assert.equal(player.dataset.downloadName, NAME);
  });
}

test("the gallery's card and detail players carry the file's name", async () => {
  const fetchImpl = async (url) => {
    if (String(url) === "/api/music/history") return ok({ tracks: [{ name: NAME, meta: {} }] });
    return ok({});
  };
  const { window } = loadAppWithPages({ fetchImpl });
  await settle();
  stubBlobUrls(window);
  runScript(window, "refreshMusicHistory();");
  await settle();
  const card = window.document.querySelector("#music-history .thumb");
  assert.ok(card, "the history card was drawn");
  card.querySelector("button.audio-play").click();
  await settle();
  assert.equal(card.querySelector("audio").dataset.downloadName, NAME);
  card.click();
  await settle();
  const detail = window.document.querySelector("#modal audio");
  assert.ok(detail, "the detail view has a player");
  assert.equal(detail.dataset.downloadName, NAME);
});

test("an image served under an encoded name is saved under its own name", async () => {
  const { window } = loadApp({ fetchImpl: async () => ok({}) });
  await settle();
  assert.equal(window.imageFilename(`/api/imagine/file/${encodeURIComponent("a b 50%.png")}`), "a b 50%.png");
  assert.equal(window.imageFilename("/api/images/x/bad%zz.png"), "bad%zz.png");
});
