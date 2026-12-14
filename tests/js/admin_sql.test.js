import { describe, expect, test } from "bun:test";
import {
  filterSchemaItems,
  formatCellValue,
  isMutatingSql,
  resultsToCsv,
} from "../../web/js/admin_sql.js";

describe("admin_sql helpers", () => {
  test("isMutatingSql detects DML outside literals and comments", () => {
    expect(isMutatingSql("SELECT * FROM characters;")).toBe(false);
    expect(isMutatingSql("SELECT 'DELETE FROM characters' AS s;")).toBe(false);
    expect(isMutatingSql("-- UPDATE profiles\nSELECT 1;")).toBe(false);
    expect(isMutatingSql("/* DELETE FROM turns */\nSELECT 1;")).toBe(false);
    expect(isMutatingSql("INSERT INTO profiles VALUES ('a');")).toBe(true);
    expect(isMutatingSql("-- comment\nUPDATE profiles SET role='member';")).toBe(true);
    expect(isMutatingSql("WITH doomed AS (SELECT id FROM profiles) DELETE FROM profiles;")).toBe(true);
  });

  test("formatCellValue formats NULL, BLOBs, numbers, and long strings safely", () => {
    expect(formatCellValue(null)).toEqual({
      text: "NULL",
      kind: "null",
      fullText: "NULL",
      truncated: false,
    });
    expect(formatCellValue("<BLOB 12 bytes>")).toEqual({
      text: "<BLOB 12 bytes>",
      kind: "blob",
      fullText: "<BLOB 12 bytes>",
      truncated: false,
    });
    expect(formatCellValue(42.5)).toEqual({
      text: "42.5",
      kind: "number",
      fullText: "42.5",
      truncated: false,
    });
    const longTxt = "a".repeat(200);
    const formatted = formatCellValue(longTxt, 50);
    expect(formatted.truncated).toBe(true);
    expect(formatted.text).toBe(`${"a".repeat(50)}…`);
    expect(formatted.fullText).toBe(longTxt);
  });

  test("resultsToCsv handles quotes, commas, newlines, and null values", () => {
    const csv = resultsToCsv(
      ["id", "note"],
      [
        [1, 'plain'],
        [2, 'has, comma & "quote"'],
        [3, null],
      ]
    );
    expect(csv).toBe('id,note\n1,plain\n2,"has, comma & ""quote"""\n3,');
  });

  test("filterSchemaItems matches views and tables by object name or column name", () => {
    const schema = {
      views: [
        { name: "v_active_characters", columns: [{ name: "slug" }, { name: "voice_id" }] },
        { name: "v_turn_perf", columns: [{ name: "llm_ttft_ms" }] },
      ],
      tables: [
        { name: "characters", columns: [{ name: "id" }, { name: "display_name" }] },
      ],
    };
    const byCol = filterSchemaItems(schema, "ttft");
    expect(byCol.views.map((v) => v.name)).toEqual(["v_turn_perf"]);
    expect(byCol.tables).toEqual([]);

    const byName = filterSchemaItems(schema, "char");
    expect(byName.views.map((v) => v.name)).toEqual(["v_active_characters"]);
    expect(byName.tables.map((t) => t.name)).toEqual(["characters"]);
  });
});
