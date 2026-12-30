// SPDX-License-Identifier: AGPL-3.0-or-later
// A filter of jest: of the test files it found, those in the folder LOCALM_JEST_PROJECT.
"use strict";
const fs = require("fs");
const path = require("path");

const folder = fs.realpathSync.native(process.env.LOCALM_JEST_PROJECT);
const inside = (file) => {
  const way = path.relative(folder, fs.realpathSync.native(file));
  return way !== ".." && !way.startsWith(".." + path.sep) && !path.isAbsolute(way);
};

// jest 30 reads the paths, older versions the objects.
module.exports = (files) => {
  const kept = files.filter(inside);
  return { filtered: [...kept, ...kept.map((test) => ({ test }))] };
};
