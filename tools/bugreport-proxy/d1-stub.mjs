// SPDX-License-Identifier: AGPL-3.0-or-later
//
// A D1 database stand-in for tests: the real SQL runs in an in-memory SQLite (node:sqlite).
// batch() runs its statements in one transaction without yielding, as D1 does; single
// first/run/all calls yield to the event loop before they run, so code that reads and then
// writes in separate calls can interleave with another request.

import { DatabaseSync } from "node:sqlite";
import { SCHEMA_SQL } from "./quota.js";

const tick = () => new Promise((resolve) => setImmediate(resolve));

function rowsOf(db, sql, args) {
  const stmt = db.prepare(sql);
  if (/^\s*select/i.test(sql) || /\breturning\b/i.test(sql)) return stmt.all(...args).map((r) => ({ ...r }));
  stmt.run(...args);
  return [];
}

export function makeD1({ schema = true } = {}) {
  const db = new DatabaseSync(":memory:");
  if (schema) db.exec(SCHEMA_SQL);
  const d1 = {
    db, batches: 0, statements: 0, failOn: null,
    fail() { if (d1.failOn === true || (typeof d1.failOn === "function" && d1.failOn())) throw new Error("D1 failed"); },
    prepare(sql) {
      const stmt = {
        sql, args: [],
        bind(...args) { stmt.args = args; return stmt; },
        async first() { await tick(); d1.fail(); d1.statements += 1; return rowsOf(db, sql, stmt.args)[0] || null; },
        async all() { await tick(); d1.fail(); d1.statements += 1; return { results: rowsOf(db, sql, stmt.args) }; },
        async run() { await tick(); d1.fail(); d1.statements += 1; return { results: rowsOf(db, sql, stmt.args) }; },
      };
      return stmt;
    },
    async batch(statements) {
      await tick();
      d1.fail();
      d1.batches += 1;
      db.exec("BEGIN");
      try {
        const out = statements.map((s) => ({ results: rowsOf(db, s.sql, s.args) }));
        db.exec("COMMIT");
        return out;
      } catch (e) {
        db.exec("ROLLBACK");
        throw e;
      }
    },
    row(period) {
      const r = db.prepare("SELECT * FROM quota WHERE period = ?").get(period);
      return r ? { ...r } : null;
    },
    rows() { return db.prepare("SELECT * FROM quota ORDER BY period").all().map((r) => ({ ...r })); },
  };
  return d1;
}
